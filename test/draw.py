import matplotlib.pyplot as plt
import numpy as np
import matplotlib

# 避免 Type 3 字体，强制使用 TrueType (Type 42)
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.family'] = 'Times New Roman'  

nodes_labels = ['[1,30]', '[31,60]', '[61,90]', '[91,120]', '[121,150]']
nodes = np.arange(len(nodes_labels))

# Data
data = {
    'On-Off': {
        'HGNet': [0.4331, 0.4638, 0.4666, 0.4803, 0.4890],
        'HTNet': [0.5388, 0.5799, 0.5614, 0.5839, 0.5919],
        'HGNet_mean': 0.4640,
        'HTNet_mean': 0.5661
    },
    'Poisson': {
        'HGNet': [0.3989, 0.3939, 0.4034, 0.4326, 0.4389],
        'HTNet': [0.4739, 0.5237, 0.5183, 0.5318, 0.5477],
        'HGNet_mean': 0.4088,
        'HTNet_mean': 0.5121
    },
    'Constant': {
        'HGNet': [0.4079, 0.4380, 0.4404, 0.4681, 0.4772],
        'HTNet': [0.5188, 0.5358, 0.5496, 0.5582, 0.5644],
        'HGNet_mean': 0.4467,
        'HTNet_mean': 0.5264
    },
    'Autocorrelated Exponentials': {
        'HGNet': [0.3130, 0.3045, 0.3033, 0.3363, 0.3427],
        'HTNet': [0.4132, 0.4434, 0.4376, 0.4719, 0.4749],
        'HGNet_mean': 0.3179,
        'HTNet_mean': 0.4505
    },
    'Modulated Exponentials': {
        'HGNet': [0.2745, 0.2682, 0.2679, 0.2866, 0.3082],
        'HTNet': [0.4093, 0.4281, 0.4149, 0.4133, 0.4349],
        'HGNet_mean': 0.2777,
        'HTNet_mean': 0.4158
    }
}

fig, axes = plt.subplots(1, 5, figsize=(16.5, 4.2), sharey=True)
traffic_types = list(data.keys())

for idx, ax in enumerate(axes):
    traffic = traffic_types[idx]
    ax.plot(nodes, data[traffic]['HGNet'], color='blue', marker='o', markersize=4, linestyle='-', label='HGNet')
    ax.plot(nodes, data[traffic]['HTNet'], color='orange', marker='o', markersize=4, linestyle='-', label='HTNet')

    ax.axhline(y=data[traffic]['HGNet_mean'], linestyle='--', color='blue', label=f"{data[traffic]['HGNet_mean']}")
    ax.axhline(y=data[traffic]['HTNet_mean'], linestyle='--', color='orange', label=f"{data[traffic]['HTNet_mean']}")

    offset = 0.015
    y_min, y_max = ax.get_ylim()
    for i, val in enumerate(data[traffic]['HGNet']):
        if val < data[traffic]['HGNet_mean']:
            ax.text(nodes[i], val - offset, f'{val:.4f}', color='blue', fontsize=7, va='top')
        else:
            ax.text(nodes[i], val + offset, f'{val:.4f}', color='blue', fontsize=7, va='bottom')

    for i, val in enumerate(data[traffic]['HTNet']):
        if val < data[traffic]['HTNet_mean']:
            ax.text(nodes[i], val - offset, f'{val:.4f}', color='orange', fontsize=7, va='top')
        else:
            ax.text(nodes[i], val + offset, f'{val:.4f}', color='orange', fontsize=7, va='bottom')

    ax.set_xlabel('Nodes', fontsize=8, labelpad=6)
    ax.set_xticks(nodes)
    ax.set_xticklabels(nodes_labels, fontsize=8)
    ax.set_ylim(0.1, 0.8)
    ax.set_xlim(-0.4, len(nodes) - 0.3)  # 给最后一个点留边距
    ax.grid(True, linestyle='--')
    ax.legend(loc='upper right', fontsize=7)

    # 图标题与X轴贴近
    ax.text(0.5, -0.16, f'({chr(97 + idx)}) {traffic}', ha='center', va='top', transform=ax.transAxes, fontsize=9)

# 减少子图间距和底部留白
fig.subplots_adjust(left=0.04, right=0.99, top=0.95, bottom=0.06, wspace=0.25)

axes[0].set_ylabel('RMSE', fontsize=9)
plt.tight_layout(rect=[0, 0.1, 1, 1])
plt.show()
plt.savefig('fig.pdf', bbox_inches='tight')