import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy import units as u
from astropy.coordinates import SkyCoord, Galactocentric
from scipy.spatial import cKDTree
from astropy.utils import iers

# 开启 Astropy 的自动坐标系数据下载
iers.conf.auto_download = False 

# ==========================================
# 1. 物理常数与配置 (The Physics)
# ==========================================
# 使用 Gravity Collaboration (2018) 和 Bennett & Bovy (2019) 的最新参数
R_0 = 8.178 * u.kpc
Z_sun = 20.8 * u.pc
# 太阳相对于 LSR 的运动 (Schonrich et al. 2010), Though astropy default is slightly different, usually fine.
V_sun = [11.1, 232.24, 7.25] * u.km / u.s # U, V(total), W

# 造父变星 P-L 关系系数 (Gaia Band, Ripepi et al. 2019 for MW)
# MW: slope a, intercept b for Wesenheit mag W = G - 1.9*(BP-RP)
# M_W = a * (logP - 1) + b (Different papers use different pivoting)
# 简化版: M_W = -5.92 * log10(P) - 2.45 (Approximate generic relation)
PL_SLOPE = -5.9
PL_INTERCEPT = -2.5 

# ==========================================
# 2. 数据读取与预处理 (Data Loading & Cleaning)
# ==========================================

def load_and_clean_data(cep_path, rc_path):
    print(">>> 正在加载数据...")
    df_cep = pd.read_csv(cep_path)
    df_rc = pd.read_csv(rc_path)

    # --- 清洗红团簇星 (RC) ---
    print(f"RC 原始数量: {len(df_rc)}")
    
    # 2.1 物理参数清洗
    # 确保列名与你的 csv header 一致
    mask_rc_phy = (
        (df_rc['teff_gspphot'] > 4600) & (df_rc['teff_gspphot'] < 5100) & 
        (df_rc['logg_gspphot'] > 2.35) & (df_rc['logg_gspphot'] < 2.55)
    )
    
    # 2.2 质量清洗
    mask_rc_qual = (
        (df_rc['parallax'] > 0) & 
        (df_rc['parallax'] / 0.05 > 5) & 
        (np.abs(df_rc['radial_velocity']) < 500)
    )
    
    df_rc = df_rc[mask_rc_phy & mask_rc_qual].copy()
    
    # 2.2.1 距离计算修复 [CRITICAL FIX]
    # Gaia Parallax 单位是 mas. 
    # 距离(pc) = 1000 / parallax(mas)
    # 距离(kpc) = 1 / parallax(mas)
    
    df_rc['dist_kpc'] = 1.0 / df_rc['parallax']
    
    # 剔除太远或太近的异常值 (只保留 0 到 30 kpc)
    df_rc = df_rc[(df_rc['dist_kpc'] > 0) & (df_rc['dist_kpc'] < 30)].copy()

    print(f"RC 清洗后数量: {len(df_rc)}")

    # --- 清洗造父变星 (Cepheids) ---
    print(f"Cepheids 原始数量: {len(df_cep)}")
    # 2.3 模式筛选
    mask_cep_mode = (
        (df_cep['type_best_classification'] == 'DCEP') & 
        (df_cep['mode_best_classification'] == 'FUNDAMENTAL') &
        (df_cep['radial_velocity'].notna()) &
        (df_cep['pf'] > 0) # 确保周期正常
    )
    df_cep = df_cep[mask_cep_mode].copy()

    # 2.4 距离计算 (P-L 关系)
    # Wesenheit Magnitude
    bp_rp = df_cep['phot_bp_mean_mag'] - df_cep['phot_rp_mean_mag']
    w_mag = df_cep['phot_g_mean_mag'] - 1.9 * bp_rp
    
    # 绝对星等 M_W
    log_p = np.log10(df_cep['pf'])
    abs_w = PL_SLOPE * log_p + PL_INTERCEPT
    
    # 距离模数 mu = m - M = 5log(d_pc) - 5
    mu = w_mag - abs_w
    
    # dist_pc = 10^((mu+5)/5)
    # dist_kpc = dist_pc / 1000
    df_cep['dist_kpc'] = (10**((mu + 5) / 5)) / 1000.0
    
    print(f"Cepheids 清洗后数量: {len(df_cep)}")

    return df_cep, df_rc

# ==========================================
# 3. 坐标转换 (Coordinate Transformation)
# ==========================================

def get_galactocentric(df):
    """
    将观测坐标 (RA, Dec, Dist, PM, RV) 转换为 银心圆柱坐标 (R, Phi, Z, Vz)
    修复了 AttributeError: 'SkyCoord' object has no attribute 'd_z'
    """
    print(">>> 正在进行坐标转换...")
    
    # 1. 创建 SkyCoord 对象
    c = SkyCoord(
        ra=df['ra'].values*u.deg, 
        dec=df['dec'].values*u.deg, 
        distance=df['dist_kpc'].values*u.kpc,
        pm_ra_cosdec=df['pmra'].values*u.mas/u.yr,
        pm_dec=df['pmdec'].values*u.mas/u.yr, 
        radial_velocity=df['radial_velocity'].values*u.km/u.s
    )
    
    # 2. 定义银心坐标系 (Galactocentric Frame)
    # 使用与 Astropy 默认一致的参数或指定参数
    gc_frame = Galactocentric(galcen_distance=R_0, z_sun=Z_sun)
    
    # 3. 转换
    galcen = c.transform_to(gc_frame)
    
    # 4. 提取位置 (R, Phi, Z)
    # Galactocentric 本质是笛卡尔坐标(x,y,z)，Astropy提供了便捷的 .cylindrical 属性转圆柱
    df['R_gc'] = galcen.cylindrical.rho.to(u.kpc).value
    df['Phi_gc'] = galcen.cylindrical.phi.to(u.deg).value
    df['Z_gc'] = galcen.z.to(u.kpc).value
    
    # 5. 提取垂直速度 Vz
    
    # 在 Galactocentric Frame 中，v_z 即为我们要的垂直速度
    df['Vz'] = galcen.v_z.to(u.km/u.s).value
    
    # 6. 基本几何筛选 (清洗掉 Z 方向极其离谱的Halo星)
    # 只保留盘面附近的星 (|Z| < 2 kpc)
    df = df[np.abs(df['Z_gc']) < 2.0].copy()
    
    return df
# ==========================================
# 4. 体积对齐 (Volume Matching) - 核心步骤
# ==========================================

def volume_match_rc_to_cepheids(df_cep, df_rc, radius_kpc=0.5):
    """
    只保留 Cepheid 周围 radius_kpc 范围内的 RC 星。
    修复了 TypeError: object of type 'NoneType' has no len()
    """
    print(f">>> 开始体积对齐 (Radius={radius_kpc} kpc)...")
    
    # 定义内部辅助函数：将球坐标转为笛卡尔坐标 (X, Y, Z) 用于距离计算
    def get_xyz_array(df):
        # 必须把角度转为弧度
        ra_rad = np.radians(df['ra'].values)
        dec_rad = np.radians(df['dec'].values)
        dist = df['dist_kpc'].values
        
        # 球坐标 -> 直角坐标
        x = dist * np.cos(dec_rad) * np.cos(ra_rad)
        y = dist * np.cos(dec_rad) * np.sin(ra_rad)
        z = dist * np.sin(dec_rad)
        
        return np.column_stack([x, y, z])

    # 1. 获取坐标数组
    coords_cep = get_xyz_array(df_cep)
    coords_rc = get_xyz_array(df_rc)
    
    # 2. 建立 KDTree
    # 我们以 Cepheids 为基准建立树 (Reference Points)
    print("  - Building KDTree regarding Cepheids...")
    tree_cep = cKDTree(coords_cep)
    
    # 3. 查询
    # 对每一颗 RC 星，寻找离它最近的 1 颗 Cepheid 的距离
    # k=1 返回两个数组: (距离, 最近邻索引)
    print("  - Querying nearest neighbors for RC stars...")
    dists, _ = tree_cep.query(coords_rc, k=1)
    
    # 4. 筛选
    # 只保留那些“离最近的造父变星距离 < 0.5 kpc”的 RC 星
    mask_match = dists < radius_kpc
    
    df_rc_matched = df_rc[mask_match].copy()
    
    print(f"体积对齐完成: {len(df_rc)} -> {len(df_rc_matched)} RC Stars retained.")
    return df_rc_matched

# ==========================================
# 5. 计算呼吸模式 (Breathing Mode Calculation)
# ==========================================

def calculate_breathing_mode(df, r_bins):
    """
    计算每个径向 bin 内的呼吸速度。
    V_breath = 0.5 * (Vz(Z>0) - Vz(Z<0))
    包含 Bootstrap 误差估计。
    """
    results = []
    
    for i in range(len(r_bins)-1):
        r_min, r_max = r_bins[i], r_bins[i+1]
        
        # 选出 bin 内的星
        subset = df[(df['R_gc'] >= r_min) & (df['R_gc'] < r_max)]
        
        if len(subset) < 10: # 样本太少跳过
            results.append({'R': (r_min+r_max)/2, 'V_breath': np.nan, 'err': np.nan})
            continue

        z_pos = subset[subset['Z_gc'] > 0]['Vz'].values
        z_neg = subset[subset['Z_gc'] < 0]['Vz'].values
        
        if len(z_pos) < 5 or len(z_neg) < 5:
            results.append({'R': (r_min+r_max)/2, 'V_breath': np.nan, 'err': np.nan})
            continue
            
        # 核心统计量：中位数 (Median) 比 平均值 (Mean) 更能抗离群点干扰
        def get_vbreath(pos_arr, neg_arr):
            return 0.5 * (np.median(pos_arr) - np.median(neg_arr))
        
        v_breath_obs = get_vbreath(z_pos, z_neg)
        
        # Bootstrap Error Estimation
        n_boot = 100
        boot_vals = []
        for _ in range(n_boot):
            p_resample = np.random.choice(z_pos, size=len(z_pos), replace=True)
            n_resample = np.random.choice(z_neg, size=len(z_neg), replace=True)
            boot_vals.append(get_vbreath(p_resample, n_resample))
            
        err = np.std(boot_vals)
        
        results.append({
            'R': (r_min + r_max) / 2,
            'V_breath': v_breath_obs,
            'err': err,
            'N_stars': len(subset)
        })
        
    return pd.DataFrame(results)

# ==========================================
# 主程序 (Main & Plotting)
# ==========================================

def main():
    # 1. 本地的 CSV 文件路径
    cepheids_file = '/Users/chihuanbin/Documents/ApJL_v2/data/cep/cep.csv' 
    rc_file = '/Users/chihuanbin/Documents/ApJL_v2/data/red_clump/red_clump.csv'
    
    # 数据加载
    df_cep, df_rc = load_and_clean_data(cepheids_file, rc_file)
    
    # 坐标转换
    df_cep = get_galactocentric(df_cep)
    df_rc = get_galactocentric(df_rc)
    
    # 这里我们做一个控制组：未对齐的 RC (Raw RC)
    # 用来展示为了科学严谨，体积对齐有多重要
    df_rc_raw = df_rc.copy()
    
    # 体积对齐 (Match)
    df_rc_matched = volume_match_rc_to_cepheids(df_cep, df_rc, radius_kpc=0.5)
    
    # 定义径向区间 (例如 6kpc 到 14kpc)
    r_bins = np.linspace(6, 14, 9) # 8 bins
    
    print(">>> 计算呼吸模式动力学...")
    res_cep = calculate_breathing_mode(df_cep, r_bins)
    res_rc = calculate_breathing_mode(df_rc_matched, r_bins)
    
    # ==========================
    # 绘图: ApJL 风格
    # ==========================
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # 绘制 RC (背景场 / Old Disk)
    ax.errorbar(res_rc['R'], res_rc['V_breath'], yerr=res_rc['err'], 
                fmt='o-', color='gray', ecolor='lightgray', capsize=3, 
                label='Red Clump (Old/Warm)', alpha=0.8)
                
    # 绘制 Cepheids (示踪粒子 / Young/Cold)
    ax.errorbar(res_cep['R'], res_cep['V_breath'], yerr=res_cep['err'], 
                fmt='s-', color='red', ecolor='salmon', capsize=3, linewidth=2,
                label='Cepheids (Young/Cold)')
    
    ax.axhline(0, color='k', linestyle='--', linewidth=0.8)
    
    ax.set_xlabel(r'Galactocentric Radius $R_{GC}$ [kpc]', fontsize=12)
    ax.set_ylabel(r'Breathing Velocity $\Delta V_{breath}$ [km/s]', fontsize=12)
    ax.set_title('Vertical Breathing Mode: Impact vs Instability', fontsize=14)
    ax.legend(fontsize=10)
    
    
    # 如果波形一致 -> External; 如果分离 -> Internal
    # ax.text(8, 4, "Scenario A: Sgr Impact?", color='red')
    
    plt.tight_layout()
    plt.savefig('Breathing_Mode_Result.png', dpi=300)
    plt.show() 
    
    print(">>> 分析完成。请检查结果图。")
    print("判据: 如果红线和灰线振幅一致，支持外部撞击；如果红线剧烈而灰线平缓，支持内部不稳定性。")

if __name__ == "__main__":
    main()
