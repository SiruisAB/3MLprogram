import numpy as np
import math

# =========================================================
# 1. 探测器角度定义 (来自于 Meegan et al. / 原文件)
#    格式: [zenith, azimuth]
# =========================================================
DetDir = {}
DetDir['n0']  = [20.58, 45.89]
DetDir['n1']  = [45.31, 45.11]
DetDir['n2']  = [90.21, 58.44]
DetDir['n3']  = [45.24, 314.87]
DetDir['n4']  = [90.27, 303.15]
DetDir['n5']  = [89.79, 3.35]
DetDir['n6']  = [20.43, 224.93]
DetDir['n7']  = [46.18, 224.62]
DetDir['n8']  = [89.97, 236.61]
DetDir['n9']  = [45.55, 135.19]
DetDir['na']  = [90.42, 123.73]
DetDir['nb']  = [90.32, 183.74]
# BGO 探测器
DetDir['b0']  = [90.0, 0.00]
DetDir['b1']  = [90.0, 180.00]
# LAT (保留定义)
DetDir['LAT-LLE'] = [0.0,0.0]
DetDir['LAT'] = [0.0,0.0]

# =========================================================
# 2. 几何向量计算类 (Vector Class & Rotation Logic)
# =========================================================
class Vector(object):
    def __init__(self, array):
        self.vector = np.array(array)

    def rotate(self, angle, axisVector):
        ang = math.radians(angle)
        matrix = self._getRotationMatrix(axisVector.vector, ang)
        return np.dot(matrix, self.vector)

    def cross(self, vector):
        return np.cross(self.vector, vector.vector)

    def _getRotationMatrix(self, axis, theta):
        axis = axis/np.sqrt(np.dot(axis, axis))
        a = np.cos(theta/2)
        b, c, d = -axis*np.sin(theta/2)
        return np.array([[a*a+b*b-c*c-d*d, 2*(b*c+a*d), 2*(b*d-a*c)],
                         [2*(b*c-a*d), a*a+c*c-b*b-d*d, 2*(c*d+a*b)],
                         [2*(b*d+a*c), 2*(c*d-a*b), a*a+d*d-b*b-c*c]])

    def norm(self):
        return np.linalg.norm(self.vector)

    def dot(self, vector):
        return np.dot(self.vector, vector.vector)

def getVector(ra, dec):
    ra1 = math.radians(ra)
    dec1 = math.radians(dec)
    cd = math.cos(dec1)
    return Vector([math.cos(ra1) * cd, math.sin(ra1) * cd, math.sin(dec1)])

def getRaDec(ra_scx, dec_scx, ra_scz, dec_scz, theta, phi):
    vx = getVector(ra_scx, dec_scx)
    vz = getVector(ra_scz, dec_scz)
    vxx = Vector(vx.rotate(phi, vz))
    vy  = Vector(vz.cross(vxx))
    vzz = vz.rotate(theta, vy)
    ra  = math.degrees(math.atan2(vzz[1], vzz[0]))
    dec = math.degrees(math.asin(vzz[2]))
    if(ra < 0):
        ra += 360.0
    return ra, dec

def getDetectorAngle(ra_scx, dec_scx, ra_scz, dec_scz, sourceRa, sourceDec, detector):
    """ 计算探测器指向的 RA/Dec """
    if detector in DetDir.keys():
        t = DetDir[detector][0]
        p = DetDir[detector][1]
        ra, dec = getRaDec(ra_scx, dec_scx, ra_scz, dec_scz, t, p)
        return ra, dec
    return 0, 0

def calculate_separation(ra1_deg, dec1_deg, ra2_deg, dec2_deg):
    """ 计算角距离 (Degree) """
    lon1 = np.deg2rad(ra1_deg)
    lat1 = np.deg2rad(dec1_deg)
    lon2 = np.deg2rad(ra2_deg)
    lat2 = np.deg2rad(dec2_deg)

    sdlon = np.sin(lon2 - lon1)
    cdlon = np.cos(lon2 - lon1)
    slat1 = np.sin(lat1)
    slat2 = np.sin(lat2)
    clat1 = np.cos(lat1)
    clat2 = np.cos(lat2)

    num1 = clat2 * sdlon
    num2 = clat1 * slat2 - slat1 * clat2 * cdlon
    denominator = slat1 * slat2 + clat1 * clat2 * cdlon
    
    distance = np.rad2deg(np.arctan2(np.sqrt(num1 ** 2 + num2 ** 2), denominator))
    return distance

# =========================================================
# 3. 主选择函数
# =========================================================
def select_best_detectors(scx_ra, scx_dec, scz_ra, scz_dec, src_ra, src_dec, n_nai=2, n_bgo=1, max_nai_angle=60.0):
    """
    根据输入的航天器姿态和源位置，选择最优的探测器。
    
    参数:
      scx_ra, scx_dec : 航天器 X 轴 RA/Dec
      scz_ra, scz_dec : 航天器 Z 轴 RA/Dec
      src_ra, src_dec : GRB 源位置 RA/Dec
      n_nai           : 需要选择的 NaI 探测器数量 (默认为 2)
      n_bgo           : 需要选择的 BGO 探测器数量 (默认为 1)
      max_nai_angle   : NaI 入射角上限（度，不含端点），不限制 BGO
      
    返回:
      selected_detectors : list (例如 ['n7', 'n8', 'b1'])
    """
    
    # 1. 计算所有 NaI 探测器的角度距离
    nai_detectors = ['n0','n1','n2','n3','n4','n5','n6','n7','n8','n9','na','nb']
    nai_angles = []

    for det in nai_detectors:
        d_ra, d_dec = getDetectorAngle(scx_ra, scx_dec, scz_ra, scz_dec, src_ra, src_dec, det)
        dist = calculate_separation(d_ra, d_dec, src_ra, src_dec)
        if dist < max_nai_angle:
            nai_angles.append((det, dist))

    # 2. 排序 NaI (距离越小越好) 并取前 n_nai 个
    nai_angles.sort(key=lambda x: x[1])
    best_nais = [item[0] for item in nai_angles[:n_nai]]
    
    # 3. 计算所有 BGO 探测器的角度距离
    bgo_detectors = ['b0', 'b1']
    bgo_angles = []
    
    for det in bgo_detectors:
        d_ra, d_dec = getDetectorAngle(scx_ra, scx_dec, scz_ra, scz_dec, src_ra, src_dec, det)
        dist = calculate_separation(d_ra, d_dec, src_ra, src_dec)
        bgo_angles.append((det, dist))
        
    # 4. 排序 BGO 并取前 n_bgo 个
    bgo_angles.sort(key=lambda x: x[1])
    best_bgos = [item[0] for item in bgo_angles[:n_bgo]]

    # 5. 返回合并列表
    return best_nais + best_bgos