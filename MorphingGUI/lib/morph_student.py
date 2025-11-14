import numpy as np
from .morph_core import indices_delaunay

# ------------------------- Funções a implementar pelos estudantes -------------------------

def pontos_medios(pA, pB):
    """
    Retorna os pontos médios (N,2) entre pA e pB.
    """
    return (pA + pB) * 0.5

def indices_pontos_medios(pA, pB):
    """
    Calcula a triangulação de Delaunay nos pontos médios e retorna (M,3) int.
    Dica: use pontos_medios + indices_delaunay().
    """
    pM = pontos_medios(pA, pB)
    return indices_delaunay(pM)

# Interpoladoras
def linear(t, a=1.0, b=0.0):
    """
    Interpolação linear: a*t + b (espera-se mapear t em [0,1]).
    """
    return a * t + b

def sigmoide(t, k):
    """
    Sigmoide centrada em 0.5, normalizada para [0,1].
    k controla a "inclinação": maior k => transição mais rápida no meio.
    """
    return 1.0 / (1.0 + np.exp(-k * (t - 0.5)))

def dummy(t):
    """
    Função 'dummy' que pode ser usada como exemplo de função constante.
    """
    if isinstance(t, np.ndarray):
        return np.full_like(t, 0.5)
    return 0.5

# Geometria / warping por triângulos
def _det3(a, b, c):
    """
    Determinante 2D para área assinada (auxiliar das baricêntricas).
    """
    return a[0] * (b[1] - c[1]) + \
           b[0] * (c[1] - a[1]) + \
           c[0] * (a[1] - b[1])

def _transf_baricentrica(pt, tri):
    """
    pt: (x,y)
    tri: (3,2) com vértices v1,v2,v3
    Retorna (w1,w2,w3); espera-se w1+w2+w3=1 quando pt está no plano do tri.
    """
    v1, v2, v3 = tri
    
    den = _det3(v1, v2, v3)
    
    if np.abs(den) < 1e-9:
        return -1, -1, -1

    w1 = _det3(pt, v2, v3) / den
    w2 = _det3(v1, pt, v3) / den
    w3 = _det3(v1, v2, pt) / den
    
    return w1, w2, w3

def _check_bari(w1, w2, w3, eps=1e-6):
    """
    Testa inclusão de ponto no triângulo usando baricêntricas (com tolerância).
    """
    return (w1 >= -eps) and (w2 >= -eps) and (w3 >= -eps)

def _tri_bbox(tri, W, H):
    """
    Retorna bounding box inteiro (xmin,xmax,ymin,ymax), recortado ao domínio [0..W-1],[0..H-1].
    """
    xmin = np.min(tri[:, 0])
    xmax = np.max(tri[:, 0])
    ymin = np.min(tri[:, 1])
    ymax = np.max(tri[:, 1])

    xmin = np.floor(xmin).astype(int)
    xmax = np.ceil(xmax).astype(int)
    ymin = np.floor(ymin).astype(int)
    ymax = np.ceil(ymax).astype(int)
    
    xmin = np.maximum(0, xmin)
    xmax = np.minimum(W - 1, xmax)
    ymin = np.maximum(0, ymin)
    ymax = np.minimum(H - 1, ymax)
    
    return xmin, xmax, ymin, ymax

def _amostra_bilinear(img_float, x, y):
    """
    Amostragem bilinear em (x,y) com clamp nas bordas.
    img_float: (H,W,3) float32 [0,1] — retorna vetor (3,).
    """
    H, W = img_float.shape[:2]
    
    x = np.clip(x, 0, W - 1)
    y = np.clip(y, 0, H - 1)
    
    x1 = int(np.floor(x))
    y1 = int(np.floor(y))
    x2 = int(np.ceil(x))
    y2 = int(np.ceil(y))
    
    dc = x - x1
    dl = y - y1
    
    a1 = img_float[y1, x1]
    a2 = img_float[y1, x2]
    a3 = img_float[y2, x1]
    a4 = img_float[y2, x2]
    
    top = (1.0 - dc) * a1 + dc * a2
    bottom = (1.0 - dc) * a3 + dc * a4
    
    cor_final = (1.0 - dl) * top + dl * bottom
    
    return cor_final

def gera_frame(A, B, pA, pB, triangles, alfa, beta):
    """
    Gera um frame intermediário por morphing com warping por triângulos.
    - A,B: imagens (H,W,3) float32 em [0,1]
    - pA,pB: (N,2) pontos correspondentes
    - triangles: (M,3) índices de triângulos
    - alfa: controla geometria (0=A, 1=B)
    - beta:  controla mistura de cores (0=A, 1=B)
    Retorna (H,W,3) float32 em [0,1].
    """
    H, W = A.shape[:2]
    I = np.zeros_like(A)

    for tri_indices in triangles:
        triA = pA[tri_indices]
        triB = pB[tri_indices]
        
        triT = (1.0 - alfa) * triA + alfa * triB
        
        xmin, xmax, ymin, ymax = _tri_bbox(triT, W, H)
        
        for y in range(ymin, ymax + 1):
            for x in range(xmin, xmax + 1):
                pt = (x, y)
                
                w1, w2, w3 = _transf_baricentrica(pt, triT)
                
                if _check_bari(w1, w2, w3):
                    weights = np.array([w1, w2, w3])
                    
                    ptA = np.dot(weights, triA)
                    
                    ptB = np.dot(weights, triB)
                    
                    corA = _amostra_bilinear(A, ptA[0], ptA[1])
                    corB = _amostra_bilinear(B, ptB[0], ptB[1])
                    
                    corT = (1.0 - beta) * corA + beta * corB
                    
                    I[y, x] = corT
            
    return I