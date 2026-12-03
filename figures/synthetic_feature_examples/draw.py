from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, PathPatch, Polygon
from matplotlib.path import Path as Shape
import numpy as np

OUTPUT = Path(__file__).resolve().parent
INK, DETAIL, ACCENT = '#253e4b', '#5c7380', '#9d3828'
FILL, BACK = '#e9f0f2', '#f6f9fa'
PANELS = [
    ('A', 'Coffin–Siris syndrome', 'European', 'Reduced normalized chin height', 'coffin_siris_european'),
    ('B', 'Kabuki syndrome', 'Asian', 'Reduced normalized chin width', 'kabuki_asian'),
    ('C', 'Down syndrome', 'African', 'Increased normalized eyebrow area', 'down_african'),
]
RIGHT_BROW_IDS = [70, 63, 105, 66, 107, 46, 53, 52, 65, 55]
LEFT_BROW_IDS = [300, 293, 334, 296, 336, 276, 283, 282, 295, 285]


def curve(ax, start, *segments, color=DETAIL, width=.8, fill='none'):
    points = [start]
    codes = [Shape.MOVETO]
    for segment in segments:
        points.extend(segment)
        codes.extend([Shape.CURVE4] * 3)
    ax.add_patch(PathPatch(Shape(points, codes), facecolor=fill, edgecolor=color,
                           linewidth=width, capstyle='round', joinstyle='round'))


def face(ax, letter):
    chin_y = 9.5 if letter == 'A' else 8
    chin_x = 8.2 if letter == 'B' else 9.4
    landmarks = {18: (0, 19), 152: (0, chin_y), 176: (-chin_x, 12.1),
                 400: (chin_x, 12.1), 234: (-24.4, 39), 454: (24.4, 39)}
    for side in [-1, 1]:
        curve(ax, (side * 23, 43), ((side * 35, 48), (side * 29, 29), (side * 22, 32)),
              color=INK, fill=FILL)
        curve(ax, (side * 25.4, 40), ((side * 29.3, 42), (side * 27, 36), (side * 25, 35)))
    curve(ax, (0, 75), ((-21, 75), (-26, 60), (-25.2, 47)), ((-25.2, 44), (-24.4, 41), (-24.4, 39)),
          ((-23.9, 25), (-15, 16), landmarks[176]), ((-5.6, chin_y), (-2.3, chin_y), landmarks[152]),
          ((2.3, chin_y), (5.6, chin_y), landmarks[400]), ((15, 16), (23.9, 25), (24.4, 39)),
          ((24.4, 41), (25.2, 44), (25.2, 47)), ((26, 60), (21, 75), (0, 75)),
          color=INK, width=1.05, fill=FILL)
    for side, ids in [(-1, RIGHT_BROW_IDS), (1, LEFT_BROW_IDS)]:
        curve(ax, (side * 4.9, 44.2), ((side * 8.8, 48.4), (side * 14.6, 48), (side * 19.1, 44.8)),
              ((side * 14.9, 42.4), (side * 9.4, 41.9), (side * 4.9, 44.2)), width=.7, fill='white')
        ax.add_patch(Circle((side * 11.9, 45), 1.85, facecolor='#a8bac0', edgecolor=INK, linewidth=.6))
        ax.add_patch(Circle((side * 11.9, 45), .72, facecolor=INK, edgecolor='none'))
        brow = [(19.8, 51), (16.9, 53), (13.2, 54.1), (9.5, 53.6), (5.2, 52),
                (19.1, 50.5), (16, 51.3), (13.1, 51.7), (9.3, 51.4), (5.4, 50.8)]
        landmarks.update({i: (side * x, y) for i, (x, y) in zip(ids, brow)})
        points = np.array([landmarks[i] for i in ids])
        center = points.mean(axis=0)
        offsets = points - center
        order = np.argsort(np.arctan2(offsets[:, 1], offsets[:, 0]))
        ax.add_patch(Polygon(points[order], closed=True, facecolor='#ddaa9f' if letter == 'C' else '#a8bac0',
                             edgecolor=ACCENT if letter == 'C' else DETAIL, linewidth=.85 if letter == 'C' else .6))
    curve(ax, (-2.2, 46), ((-2.6, 42.4), (-3.1, 39.4), (-4.1, 36.8)))
    curve(ax, (-5.2, 35.5), ((-6, 32.4), (-3.3, 32.1), (-2.1, 33.3)),
          ((-.8, 31.5), (.8, 31.5), (2.1, 33.3)), ((3.3, 32.1), (6, 32.4), (5.2, 35.5)))
    curve(ax, (-8, 24.4), ((-4.4, 25), (-3, 26.4), (0, 25.7)),
          ((3, 26.4), (4.4, 25), (8, 24.4)), ((4.1, 21.7), (-4.1, 21.7), (-8, 24.4)),
          width=.65, fill='#d6e1e5')
    curve(ax, (-7.7, 24.3), ((-3, 24.4), (3, 24.4), (7.7, 24.3)), width=.6)
    curve(ax, (-3.1, 19.4), ((-1.5, 19), (1.5, 19), (3.1, 19.4)), width=.55)
    return landmarks


def line(ax, a, b, *, dashed=False, width=1.05, color=ACCENT):
    ax.plot([a[0], b[0]], [a[1], b[1]], '--' if dashed else '-', color=color,
            linewidth=width, solid_capstyle='round', zorder=6)


def dot(ax, point):
    ax.plot(*point, marker='o', markersize=2.5, markerfacecolor=ACCENT, markeredgecolor='white',
            markeredgewidth=.35, zorder=7)


def annotate(ax, letter, landmarks):
    if letter == 'A':
        bracket_x = 30
        a, b = landmarks[18], landmarks[152]
        for endpoint in [a, b]:
            x, y = endpoint
            line(ax, endpoint, (bracket_x, y), width=.58)
            line(ax, (bracket_x - 1.35, y), (bracket_x + 1.35, y))
            dot(ax, (x, y))
        line(ax, (bracket_x, b[1]), (bracket_x, a[1]))
    elif letter == 'B':
        bracket_y = 4.2
        a, b = landmarks[176], landmarks[400]
        for endpoint in [a, b]:
            x, y = endpoint
            line(ax, endpoint, (x, bracket_y), width=.58)
            line(ax, (x, bracket_y - 1.35), (x, bracket_y + 1.35))
            dot(ax, endpoint)
        line(ax, (a[0], bracket_y), (b[0], bracket_y))
    else:
        a, b = landmarks[234], landmarks[454]
        line(ax, a, b, dashed=True, width=.75, color=DETAIL)
        for x, y in [a, b]:
            line(ax, (x, y - 1.35), (x, y + 1.35), width=.75, color=DETAIL)
        ax.text(0, 4.0, 'Dashed line: cheekbone width', color=INK, fontsize=7, ha='center', va='center')


def panel(ax, spec):
    letter, syndrome, group, finding, _ = spec
    ax.set(xlim=(-40, 40), ylim=(0, 77), aspect='equal', xticks=[], yticks=[])
    ax.set_facecolor(BACK)
    for spine in ax.spines.values():
        spine.set_color('#dbe5e8')
        spine.set_linewidth(.65)
    landmarks = face(ax, letter)
    annotate(ax, letter, landmarks)
    ax.text(.02, 1.075, letter, transform=ax.transAxes, color=ACCENT, fontsize=11, weight='bold', va='bottom')
    ax.text(.12, 1.075, syndrome, transform=ax.transAxes, color=INK, fontsize=9.6, weight='bold', va='bottom')
    ax.text(.12, 1.015, f'Recorded group: {group}', transform=ax.transAxes, color=DETAIL, fontsize=7.5, va='bottom')
    ax.text(.5, -.035, finding, transform=ax.transAxes, color=ACCENT, fontsize=8.3, weight='bold',
            ha='center', va='top')


def render(specs, stem, pdf=False):
    fig, axes = plt.subplots(1, len(specs), figsize=(2.5 * len(specs), 3.18))
    fig.subplots_adjust(left=.035, right=.965, bottom=.15, top=.817, wspace=.11)
    for ax, spec in zip(np.atleast_1d(axes), specs):
        panel(ax, spec)
    fig.text(.5, .035, 'Synthetic measurement schematics · AI-assisted', ha='center', color=INK, fontsize=7.5)
    fig.savefig(OUTPUT / f'{stem}.png', dpi=300, facecolor='white')
    if pdf:
        fig.savefig(OUTPUT / f'{stem}.pdf', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    for spec in PANELS:
        render([spec], f'panel_{spec[0]}_{spec[-1]}')
    render(PANELS, 'figure_synthetic_feature_examples_combined', pdf=True)
