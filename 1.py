import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.preprocessing import StandardScaler

# 读取数据
df = pd.read_csv("results.csv")
output_root = "gp_surfaces"
os.makedirs(output_root, exist_ok=True)

# 准备训练数据
X = df[["pressure", "speed", "height"]].values
y = df["A"].values

# 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# GP模型
kernel = RBF(length_scale=[1, 1 ,1], 
             length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1e-4, 
                                                            noise_level_bounds=(1e-6, 1e-1))
gpr = GaussianProcessRegressor(kernel=kernel, 
                               normalize_y=True, 
                               n_restarts_optimizer=10, 
                               random_state=0)
gpr.fit(X_scaled, y)
print("Optimized kernel:")
print(gpr.kernel_)

# 生成三维网格（压力、速度、高度）
pressure_range = np.linspace(df["pressure"].min(), df["pressure"].max(), 30)
speed_range   = np.linspace(df["speed"].min(),   df["speed"].max(),   30)
height_range  = np.linspace(df["height"].min(),  df["height"].max(),  30)
P, S, H = np.meshgrid(pressure_range, speed_range, height_range, indexing='ij')  # 建议使用 indexing='ij' 保持顺序

# 展平并预测
X_grid = np.column_stack([P.ravel(), S.ravel(), H.ravel()])
X_grid_scaled = scaler.transform(X_grid)
y_pred, y_std = gpr.predict(X_grid_scaled, return_std=True)
A_pred = y_pred.reshape(P.shape)  # 三维数组

# ========== 方案一：3D散点图（所有网格点） ==========
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# 展平用于 scatter
P_flat = P.ravel()
S_flat = S.ravel()
H_flat = H.ravel()
A_flat = A_pred.ravel()

# GP预测点（半透明，较小）
sc = ax.scatter(P_flat, S_flat, H_flat, c=A_flat, cmap='viridis', s=10, alpha=0.5, label='GP predictions')

# 原始实验数据点（黑色边缘，较大）
ax.scatter(df["pressure"], df["speed"], df["height"],
           c=df["A"], cmap='viridis', s=50, edgecolor='k', linewidth=0.5,
           marker='o', label='Experimental data')

ax.set_xlabel('Pressure')
ax.set_ylabel('Speed')
ax.set_zlabel('Height')
ax.set_title('3D Parameter Space colored by Printability Index (A)')

# 颜色条
cbar = fig.colorbar(sc, ax=ax, shrink=0.5, aspect=20, pad=0.1)
cbar.set_label('A (Printability Index)')

# 图例
ax.legend()

# 保存图片
save_path = os.path.join(output_root, "3D_scatter_all_params.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.show()
plt.close(fig)