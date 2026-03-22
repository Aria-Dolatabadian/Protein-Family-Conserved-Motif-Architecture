import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage

# -----------------------
# MOTIF COLORS
# -----------------------
motif_colors = {
    'Motif 1': '#00A651',
    'Motif 2': '#FFD700',
    'Motif 3': '#FFB6C1',
    'Motif 4': '#008B8B',
    'Motif 5': '#DC143C',
    'Motif 6': '#A9A9A9',
    'Motif 7': '#90EE90',
    'Motif 8': '#FFA500',
    'Motif 9': '#4B0082',
    'Motif 10': '#FFB347',
    'Motif 11': '#808080',
    'Motif 12': '#FF6347',
    'Motif 13': '#90EE90',
    'Motif 14': '#FFB6C1',
    'Motif 15': '#87CEEB',
}

# -----------------------
# LOAD DATA
# -----------------------
df = pd.read_excel('epf_epfl_motifs_v2.xlsx')
motif_cols = [col for col in df.columns if 'Start' in col]

# -----------------------
# CREATE BINARY MATRIX
# -----------------------
cluster_data = []
for _, row in df.iterrows():
    motif_vector = []
    for motif_col in motif_cols:
        has_motif = pd.notna(row[motif_col]) and row[motif_col] != ''
        motif_vector.append(1 if has_motif else 0)
    cluster_data.append(motif_vector)

cluster_data = np.array(cluster_data)

# -----------------------
# CLUSTERING
# -----------------------
linkage_matrix = linkage(cluster_data.astype(float),
                         method='average',
                         metric='jaccard',
                         optimal_ordering=True)

# Add small offset to avoid zero-length branches
linkage_matrix[:, 2] += 0.05

# -----------------------
# FIGURE SETUP
# -----------------------
fig = plt.figure(figsize=(20, 14))
gs = fig.add_gridspec(1, 3, width_ratios=[0.2, 0.08, 1], wspace=0.01)

ax_dendro = fig.add_subplot(gs[0])
ax_labels = fig.add_subplot(gs[1])
ax_main = fig.add_subplot(gs[2])

# -----------------------
# DENDROGRAM (WITH COLORS)
# -----------------------
max_d = np.max(linkage_matrix[:, 2])
color_threshold = max_d * 0.5

dendro = dendrogram(
    linkage_matrix,
    ax=ax_dendro,
    orientation='left',
    no_labels=True,
    color_threshold=color_threshold,
    above_threshold_color='black'
)

# Expand x-axis for visibility
x_min, x_max = ax_dendro.get_xlim()
ax_dendro.set_xlim(x_min, x_max * 1.3)

# -----------------------
# ORDERING
# -----------------------
order_indices = dendro['leaves']
sorted_df = df.iloc[order_indices].reset_index(drop=True)
sorted_names = sorted_df['Protein ID'].values

y_positions = np.arange(len(sorted_df)) * 10 + 5

# -----------------------
# ADD TERMINAL BRANCHES
# -----------------------
leaf_x = x_max * 0.02
for y in y_positions:
    ax_dendro.plot([0, leaf_x], [y, y],
                   color='black', linewidth=1.2, zorder=2)

# -----------------------
# LABEL PANEL
# -----------------------
ax_labels.set_xlim(0, 1)
ax_labels.set_ylim(ax_dendro.get_ylim())
ax_labels.axis('off')

for y_pos, protein_name in zip(y_positions, sorted_names):
    ax_labels.text(0.5, y_pos, protein_name,
                   ha='center', va='center',
                   fontsize=8, fontweight='bold')

    ax_labels.plot([0.05, 0.95], [y_pos, y_pos],
                   'k-', linewidth=0.3, alpha=0.3)

# -----------------------
# MAIN PANEL (FIXED LAYERING)
# -----------------------
motif_height = 4

for y_idx, y_pos in enumerate(y_positions):
    row = sorted_df.iloc[y_idx]

    # Draw baseline BEHIND everything
    ax_main.plot([0, 80], [y_pos, y_pos],
                 color='black',
                 linewidth=1,
                 alpha=0.4,
                 zorder=0)

    # Draw motifs ON TOP
    for motif_col in motif_cols:
        motif_name = motif_col.replace(' Start', '')
        start_col = motif_col
        end_col = motif_col.replace(' Start', ' End')

        start_pos = row[start_col]
        end_pos = row[end_col]

        if pd.notna(start_pos) and pd.notna(end_pos) and start_pos != '' and end_pos != '':
            try:
                start = float(start_pos)
                end = float(end_pos)
                width = end - start
                color = motif_colors.get(motif_name, '#CCCCCC')

                rect = FancyBboxPatch(
                    (start, y_pos - motif_height / 2),
                    width,
                    motif_height,
                    boxstyle="round,pad=0.01",
                    facecolor=color,
                    edgecolor='black',
                    linewidth=0.7,
                    zorder=2
                )
                ax_main.add_patch(rect)

                # Text on TOP
                if width > 3:
                    motif_num = motif_name.replace('Motif ', '')
                    ax_main.text((start + end) / 2, y_pos,
                                 motif_num,
                                 ha='center', va='center',
                                 fontsize=6,
                                 fontweight='bold',
                                 zorder=3)

            except:
                continue

# -----------------------
# FORMATTING
# -----------------------
ax_main.set_xlim(0, 80)
ax_main.set_ylim(ax_dendro.get_ylim())
ax_labels.set_ylim(ax_dendro.get_ylim())

ax_main.set_xlabel('Position (aa)', fontsize=12, fontweight='bold')
ax_main.set_title('EPF/EPFL Protein Family: Conserved Motif Architecture',
                  fontsize=13, fontweight='bold')

ax_main.set_yticks([])
ax_main.set_xticks(np.arange(0, 81, 20))

ax_dendro.set_xlabel('Distance', fontsize=10, fontweight='bold')
ax_dendro.set_title('Hierarchical\nClustering', fontsize=10, fontweight='bold')

# -----------------------
# LEGEND
# -----------------------
legend_patches = [
    mpatches.Patch(facecolor=color, edgecolor='black', label=motif)
    for motif, color in sorted(
        motif_colors.items(),
        key=lambda x: int(x[0].replace('Motif ', ''))
    )
]

ax_main.legend(handles=legend_patches,
               loc='upper left',
               bbox_to_anchor=(1.01, 1),
               fontsize=9,
               title='Motifs')

# -----------------------
# SAVE
# -----------------------
plt.subplots_adjust(left=0.05, right=0.85, top=0.95, bottom=0.08)

plt.savefig('epf_epfl_motif_architecture.png',
            dpi=300, bbox_inches='tight')

plt.show()
