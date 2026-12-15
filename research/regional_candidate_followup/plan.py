COFFIN = 'Coffin-Siris syndrome__46fda5b4'
KABUKI = 'Kabuki syndrome__fa463433'
DOWN = 'DOWN SYNDROME__9402613d'
MABRY = 'Hyperphosphatasia with mental retardation syndrome__adb3373e'

BROWS = ('eb_inter_distance',) + tuple(
    f'eb_{family}_{side}'
    for family, sides in [('thickness', 'r l mean asym'), ('arch', 'r l mean asym'),
                          ('position', 'r l mean asym'), ('medial_flare', 'r l mean'),
                          ('lateral_thickness', 'r l mean asym')]
    for side in sides.split()
)
EYES = tuple(
    f'{family}_{side}'
    for family, sides in [('eye_fissure_length', 'r l mean asym'), ('eye_fissure_slant', 'r l mean asym'),
                          ('eye_fissure_aspect', 'r l mean'), ('eye_epicanthus_angle', 'r l mean asym'),
                          ('eye_area', 'r l mean asym'), ('eye_fissure_fill', 'r l mean'),
                          ('iris_offset_x', 'r l'), ('iris_offset_y', 'r l')]
    for side in sides.split()
) + ('inter_canthal_distance', 'outer_canthal_distance', 'canthal_to_pupillary_ratio',
     'gaze_asym_x', 'gaze_asym_y', 'gaze_asym_norm')
NOSE = ('nose_base_width', 'nose_ala_height_r', 'nose_ala_height_l', 'nose_ala_height_mean', 'nose_ala_height_asym',
        'ala_flare_angle', 'columella_hang_below_ala', 'nose_to_face_area_ratio')

TARGETS = (
    (COFFIN, 'chin_height', 'Coffin–Siris · Chin height', 'Chin and jaw', 1,
     ('chin_height', 'chin_pointedness_angle'), 'Menton 152 is reused by the pointedness angle.'),
    (KABUKI, 'chin_width', 'Kabuki · Chin width', 'Chin and jaw', 1,
     ('chin_width', 'chin_pointedness_angle'), 'Chin anchors 176 and 400 are reused by the pointedness angle.'),
    (DOWN, 'eb_thickness_mean', 'Down syndrome · Eyebrow area', 'Eyebrows', 2, BROWS,
     'Both brow polygons supply all upper and lower brow anchors. Every eyebrow feature uses those anchors directly or '
     'through its side-specific inputs.'),
    (MABRY, 'nose_base_width', 'Mabry · Nasal base width', 'Nose', 1, NOSE,
     'Alar anchors 98 and 327 enter alar height, flare, columella offset and the nasal area polygon.'),
    (MABRY, 'chin_height', 'Mabry · Chin height', 'Chin and jaw', 1,
     ('chin_height', 'chin_pointedness_angle'), 'Menton 152 is reused by the pointedness angle.'),
    (KABUKI, 'eye_fissure_length_r', 'Kabuki · Right eye fissure length', 'Eyes and gaze', 1, EYES,
     'Remove the bilateral canthal-length family and descendants or shared anchors from either side. These include '
     'slant, aspect, canthal span, epicanthal angle, contour area, fill, iris offsets and gaze asymmetry.'),
)
NORMALIZERS = ('midface_width', 'mouth_width')
