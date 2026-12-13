import numpy as np
import math

# =========================================================
# 1. 探测器角度定义 (来自于 Meegan et al. / 原文件)
#    格式: [zenith, azimuth]
# =========================================================
DetDir = {"n0": [20.58, 45.89], "n1": [45.31, 45.11], "n2": [90.21, 58.44], "n3": [45.24, 314.87], "n4": [90.27, 303.15],
          "n5": [89.79, 3.35], "n6": [20.43, 224.93], "n7": [46.18, 224.62], "n8": [89.97, 236.61], "n9": [45.55, 135.19],
          "na": [90.42, 123.73], "nb": [90.32, 183.74], "b0": [90.0, 0.00], "b1": [90.0, 180.00], "LAT-LLE": [0.0, 0.0],
          "LAT": [0.0, 0.0]}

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
    ra1, dec1 = math.radians(ra), math.radians(dec)
    cd = math.cos(dec1)
    return Vector([math.cos(ra1) * cd, math.sin(ra1) * cd, math.sin(dec1)])

def getRaDec(ra_scx, dec_scx, ra_scz, dec_scz, theta, phi):
    vx, vz = getVector(ra_scx, dec_scx), getVector(ra_scz, dec_scz)
    vxx = Vector(vx.rotate(phi, vz))
    vy  = Vector(vz.cross(vxx))
    vzz = vz.rotate(theta, vy)
    ra, dec = math.degrees(math.atan2(vzz[1], vzz[0])), math.degrees(math.asin(vzz[2]))
    if(ra < 0):
        ra += 360.0
    return ra, dec

def getDetectorAngle(ra_scx, dec_scx, ra_scz, dec_scz, sourceRa, sourceDec, detector):
    """ 计算探测器指向的 RA/Dec """
    if detector in DetDir:
        return getRaDec(ra_scx, dec_scx, ra_scz, dec_scz, *DetDir[detector])
    return 0, 0

def calculate_separation(ra1_deg, dec1_deg, ra2_deg, dec2_deg):
    """ 计算角距离 (Degree) """
    lon1, lat1 = np.deg2rad(ra1_deg), np.deg2rad(dec1_deg)
    lon2, lat2 = np.deg2rad(ra2_deg), np.deg2rad(dec2_deg)

    sdlon, cdlon = np.sin(lon2 - lon1), np.cos(lon2 - lon1)
    slat1, slat2 = np.sin(lat1), np.sin(lat2)
    clat1, clat2 = np.cos(lat1), np.cos(lat2)

    num1 = clat2 * sdlon
    num2 = clat1 * slat2 - slat1 * clat2 * cdlon
    denominator = slat1 * slat2 + clat1 * clat2 * cdlon
    
    return np.rad2deg(np.arctan2(np.sqrt(num1 ** 2 + num2 ** 2), denominator))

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
    
    def nearest(detectors, count, *, apply_nai_cut=False):
        angles = []
        for det in detectors:
            ra, dec = getDetectorAngle(scx_ra, scx_dec, scz_ra, scz_dec, src_ra, src_dec, det)
            dist = calculate_separation(ra, dec, src_ra, src_dec)
            if not apply_nai_cut or dist < max_nai_angle:
                angles.append((det, dist))
        angles.sort(key=lambda item: item[1])
        return [det for det, _ in angles[:count]]

    nai = [f"n{i:x}" for i in range(12)]
    return nearest(nai, n_nai, apply_nai_cut=True) + nearest(("b0", "b1"), n_bgo)
