import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import astropy.units as u
import astropy.coordinates as coord
from astropy.coordinates import SkyCoord, Galactocentric

# ==========================================
# 1. 基础配置
# ==========================================
# 文件路径 
CEP_PATH = '/Users/chihuanbin/Documents/ApJL_v2/data/cep/cep.csv' 
RC_PATH = '/Users/chihuanbin/Documents/ApJL_v2/data/red_clump/red_clump.csv'      

# 银河系参数
R_OT = 8.122  # 太阳到银心的距离 (kpc) GRAVITY 2018
Z_SUN = 0.0208 
VC = 233.0     

# P-L 关系系数
PL_SLOPE = -3.31
PL_INTERCEPT = -2.63

# ==========================================
# 2. 数据加载 
# ==========================================
def load_and_clean_data(cep_path):
    print(">>> 正在加载 Cepheids 数据...")
    df_cep = pd.read_csv(cep_path)

    # 筛选模式
    mask_cep_mode = (
        (df_cep['type_best_classification'] == 'DCEP') & 
        (df_cep['mode_best_classification'] == 'FUNDAMENTAL') &
        (df_cep['radial_velocity'].notna()) &
        (df_cep['pf'] > 0)
    )
    df_cep = df_cep[mask_cep_mode].copy()

    # 计算距离
    bp_rp = df_cep['phot_bp_mean_mag'] - df_cep['phot_rp_mean_mag']
    w_mag = df_cep['phot_g_mean_mag'] - 1.9 * bp_rp
    log_p = np.log10(df_cep['pf'])
    abs_w = PL_SLOPE * log_p + PL_INTERCEPT
    mu = w_mag - abs_w
    df_cep['dist_kpc'] = (10**((mu + 5) / 5)) / 1000.0
    
    print(f"Cepheids 数量: {len(df_cep)}")
    return df_cep

# ==========================================
# 3. 坐标转换 (计算 R, Phi, Z, Vz)
# ==========================================
def get_galactocentric_cylindrical(df):
    print(">>> 正在进行坐标转换...")
    c = SkyCoord(
        ra=df['ra'].values*u.deg, 
        dec=df['dec'].values*u.deg, 
        distance=df['dist_kpc'].values*u.kpc,
        pm_ra_cosdec=df['pmra'].values*u.mas/u.yr, 
        pm_dec=df['pmdec'].values*u.mas/u.yr, 
        radial_velocity=df['radial_velocity'].values*u.km/u.s
    )
    
    gc_frame = Galactocentric(
        galcen_distance=R_OT*u.kpc,
        z_sun=Z_SUN*u.kpc,
        galcen_v_sun=coord.CartesianDifferential([11.1, 232.24+12.24, 7.25]*u.km/u.s)
    )
    
    gc_coords = c.transform_to(gc_frame)
    
    # 提取圆柱坐标
    # rho 由 x, y 组成，即 R_gal
    df['R_gc'] = np.sqrt(gc_coords.x.value**2 + gc_coords.y.value**2)
    # phi: 方位角 (0 指向太阳方向或银心方向，视 astropy 版本，通常 arctan2(y, x))
    df['phi_rad'] = np.arctan2(gc_coords.y.value, gc_coords.x.value)
    df['Z_gc'] = gc_coords.z.value
    df['v_z'] = gc_coords.v_z.value
    
    return df

# ==========================================
# 4. 二维网格化计算呼吸速度
# ==========================================
def compute_2d_breathing_map(df, r_min=4, r_max=16, r_bins=12, phi_bins=12):
    """
    为了看到局部细节，我们将空间划分为 (R, Phi) 网格。
    在每个网格内计算: 0.5 * (mean(Vz_up) - mean(Vz_down))
    """
    print(">>> 正在计算 2D 呼吸图...")
    
    # 定义网格边界
    r_edges = np.linspace(r_min, r_max, r_bins + 1)
    phi_edges = np.linspace(-np.pi, np.pi, phi_bins + 1)
    
    # 结果矩阵
    map_breath = np.zeros((phi_bins, r_bins))
    map_count = np.zeros((phi_bins, r_bins)) # 记录星星数量用于debug
    
    # 网格中心用于画图
    r_centers = (r_edges[:-1] + r_edges[1:]) / 2
    phi_centers = (phi_edges[:-1] + phi_edges[1:]) / 2
    
    # 避免循环太慢，使用 pandas 的 groupby 或简单循环
    # 鉴于 bin 不多，简单双重循环逻辑最清晰
    
    for i in range(phi_bins):
        for j in range(r_bins):
            # 获取当前 bin 的范围
            phi_low, phi_high = phi_edges[i], phi_edges[i+1]
            r_low, r_high = r_edges[j], r_edges[j+1]
            
            # 筛选该 bin 内的星
            mask = (
                (df['phi_rad'] >= phi_low) & (df['phi_rad'] < phi_high) &
                (df['R_gc'] >= r_low) & (df['R_gc'] < r_high)
            )
            subset = df[mask]
            
            if len(subset) < 4: # 如果星星太少，该区域设为 NaN
                map_breath[i, j] = np.nan
                continue
                
            # 分割上下平面
            upper = subset[subset['Z_gc'] > 0]
            lower = subset[subset['Z_gc'] < 0]
            
            # 只有当上下都有足够星星时才计算呼吸，否则数据不可靠
            if len(upper) >= 2 and len(lower) >= 2:
                vz_up = upper['v_z'].mean()
                vz_down = lower['v_z'].mean()
                
                # 呼吸速度公式
                v_breath = 0.5 * (vz_up - vz_down)
                map_breath[i, j] = v_breath
                map_count[i, j] = len(subset)
            else:
                map_breath[i, j] = np.nan
                
    return r_edges, phi_edges, map_breath, map_count

# ==========================================
# 5. 绘图
# ==========================================
def plot_polar_map(r_edges, phi_edges, map_data):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='polar')
    
    # 准备网格
    # pcolormesh 需要的是边界
    Phi, R = np.meshgrid(phi_edges, r_edges)
    
    # 绘制热力图 (注意 transpose，因为 meshgrid 顺序)
    # 使用 RdBu_r 颜色条：红色正(膨胀)，蓝色负(收缩)，白色0
    mesh = ax.pcolormesh(Phi, R, map_data.T, cmap='RdBu_r', vmin=-10, vmax=10, shading='flat', alpha=0.9)
    
    # 标注太阳位置
    # 在 Galactocentric 中，太阳通常在 X=-8, Y=0 -> Phi = pi or -pi (180度)
    # 具体取决于 astropy 的定义，通常 X轴连接太阳-银心。
    # 我们画在 8.12 kpc, phi=180度 (pi) 处作为参考
    ax.scatter([np.pi], [8.12], s=200, c='gold', marker='*', edgecolors='black', label='Sun', zorder=10)
    
    # 美化
    ax.set_theta_zero_location("W") # 让 0 度朝右（根据习惯，可选）
    ax.set_rlabel_position(45)      # 径向标签位置
    ax.set_ylim(0, 16)
    
    cb = plt.colorbar(mesh, pad=0.1)
    cb.set_label(r'Breathing Velocity $\Delta V_{breath}$ [km/s]', fontsize=12)
    
    plt.title('Cepheids Breathing Mode Map (Top-Down View)', fontsize=15, y=1.05)
    # plt.legend(loc='upper right', bbox_to_anchor=(1.1, 1.1))
    
    # 加上 9.5 kpc 的圈
    theta = np.linspace(0, 2*np.pi, 100)
    ax.plot(theta, [9.5]*100, 'k--', alpha=0.5, label='9.5 kpc Peak')
    plt.legend()
    plt.savefig('Breathing_Mode_2d_map.png', dpi=300)
    plt.show()

# ==========================================
# 主程序
# ==========================================
def main():
    # 1. 加载
    df_cep = load_and_clean_data(CEP_PATH)
    
    # 2. 坐标
    df_cep = get_galactocentric_cylindrical(df_cep)
    
    # 3. 计算 2D Map
    # 调整 bin 的数量：bins越少，每格星星越多，统计越准，分辨率越低
    # 建议 R方向步长 1kpc, Phi方向步长 30-45度
    r_bins = 10  # 4-14 kpc, roughly 1 kpc per bin
    phi_bins = 8 # 360 / 8 = 45 degrees per bin
    
    r_edges, phi_edges, map_breath, map_count = compute_2d_breathing_map(
        df_cep, r_min=4, r_max=16, r_bins=r_bins, phi_bins=phi_bins
    )
    
    # 4. 画图
    plot_polar_map(r_edges, phi_edges, map_breath)

if __name__ == "__main__":
    main()
