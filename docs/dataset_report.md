# Dataset Inspection Report

This document was generated automatically by `scripts/01_inspect_datasets.py`.

- `mv_inlier`: inlier ratio of frame i→j reprojected depth consistency (occlusions excluded, tolerance max(3cm, 3%)). High when the pose/scale conventions are correct.
- Dynamic scenes (Bonn, TUM walking) are expected to show somewhat lower inlier ratios because of moving people.

## 7scenes  — status: ok, 46 sequences

| Sequence | Frames | Resolution | Depth | Pose | Depth valid ratio | Depth range (m) | mv_inlier | mv_median(m) | Read failures |
|---|---|---|---|---|---|---|---|---|---|
| chess/seq-03 | 1000 | 640x480 | O | O | 0.847 | [0.801, 3.975] | 0.986 | 0.0071 | 0/6 |
| office/seq-02 | 1000 | 640x480 | O | O | 0.869 | [0.801, 3.458] | 0.993 | 0.006 | 0/6 |
| office/seq-05 | 1000 | 640x480 | O | O | 0.914 | [0.801, 3.293] | 0.988 | 0.0069 | 0/6 |
| office/seq-08 | 1000 | 640x480 | O | O | 0.85 | [0.801, 3.679] | 0.984 | 0.0109 | 0/6 |
| pumpkin/seq-01 | 1000 | 640x480 | O | O | 0.811 | [1.148, 3.975] | 0.985 | 0.012 | 0/6 |
| pumpkin/seq-03 | 1000 | 640x480 | O | O | 0.814 | [0.987, 3.975] | 0.994 | 0.0104 | 0/6 |
| pumpkin/seq-06 | 1000 | 640x480 | O | O | 0.852 | [1.016, 3.93] | 0.995 | 0.0098 | 0/6 |
| pumpkin/seq-07 | 1000 | 640x480 | O | O | 0.87 | [1.243, 3.975] | 0.997 | 0.0097 | 0/6 |
| redkitchen/seq-03 | 1000 | 640x480 | O | O | 0.751 | [0.801, 3.975] | 0.992 | 0.006 | 0/6 |
| redkitchen/seq-04 | 1000 | 640x480 | O | O | 0.866 | [0.801, 3.493] | 0.991 | 0.0074 | 0/6 |
| redkitchen/seq-05 | 1000 | 640x480 | O | O | 0.915 | [1.083, 3.975] | 0.978 | 0.0099 | 0/6 |
| stairs/seq-02 | 500 | 640x480 | O | O | 0.868 | [0.828, 3.975] | 0.984 | 0.0074 | 0/6 |

## tum  — status: ok, 7 sequences

| Sequence | Frames | Resolution | Depth | Pose | Depth valid ratio | Depth range (m) | mv_inlier | mv_median(m) | Read failures |
|---|---|---|---|---|---|---|---|---|---|
| rgbd_dataset_freiburg2_desk_with_person | 3752 | 640x480 | O | O | 0.729 | [0.909, 9.2] | 0.973 | 0.0107 | 0/6 |
| rgbd_dataset_freiburg3_sitting_halfspher | 1080 | 640x480 | O | O | 0.791 | [0.915, 9.87] | 0.906 | 0.0183 | 0/6 |
| rgbd_dataset_freiburg3_sitting_xyz | 1239 | 640x480 | O | O | 0.668 | [1.381, 9.87] | 0.927 | 0.0189 | 0/6 |
| rgbd_dataset_freiburg3_walking_halfspher | 1038 | 640x480 | O | O | 0.626 | [0.728, 9.87] | 0.804 | 0.0383 | 0/6 |
| rgbd_dataset_freiburg3_walking_rpy | 884 | 640x480 | O | O | 0.619 | [0.948, 9.87] | 0.775 | 0.0613 | 0/6 |
| rgbd_dataset_freiburg3_walking_static | 723 | 640x480 | O | O | 0.598 | [1.126, 9.87] | 0.917 | 0.0179 | 0/6 |
| rgbd_dataset_freiburg3_walking_xyz | 837 | 640x480 | O | O | 0.617 | [1.206, 9.87] | 0.74 | 0.0998 | 0/6 |

## bonn  — status: ok, 10 sequences

| Sequence | Frames | Resolution | Depth | Pose | Depth valid ratio | Depth range (m) | mv_inlier | mv_median(m) | Read failures |
|---|---|---|---|---|---|---|---|---|---|
| rgbd_bonn_crowd | 928 | 640x480 | O | O | 0.73 | [1.09, 4.19] | 0.679 | 0.3574 | 0/6 |
| rgbd_bonn_crowd2 | 895 | 640x480 | O | O | 0.84 | [0.572, 4.582] | 0.702 | 0.1131 | 0/6 |
| rgbd_bonn_crowd3 | 847 | 640x480 | O | O | 0.841 | [0.595, 4.774] | 0.636 | 0.1594 | 0/6 |
| rgbd_bonn_kidnapping_box | 1089 | 640x480 | O | O | 0.87 | [0.962, 3.816] | 0.536 | 0.1325 | 0/6 |
| rgbd_bonn_kidnapping_box2 | 1291 | 640x480 | O | O | 0.864 | [1.255, 3.903] | 0.448 | 0.2439 | 0/6 |
| rgbd_bonn_moving_obstructing_box | 589 | 640x480 | O | O | 0.868 | [0.675, 3.859] | 0.45 | 0.1364 | 0/6 |
| rgbd_bonn_moving_obstructing_box2 | 783 | 640x480 | O | O | 0.864 | [0.694, 3.433] | 0.643 | 0.053 | 0/6 |
| rgbd_bonn_person_tracking | 580 | 640x480 | O | O | 0.857 | [1.381, 4.708] | 0.664 | 0.1029 | 0/6 |
| rgbd_bonn_placing_obstructing_box | 994 | 640x480 | O | O | 0.859 | [0.691, 3.816] | 0.65 | 0.0667 | 0/6 |
| rgbd_bonn_removing_obstructing_box | 961 | 640x480 | O | O | 0.869 | [0.537, 3.994] | 0.675 | 0.0569 | 0/6 |

## nrgbd  — status: ok, 9 sequences

| Sequence | Frames | Resolution | Depth | Pose | Depth valid ratio | Depth range (m) | mv_inlier | mv_median(m) | Read failures |
|---|---|---|---|---|---|---|---|---|---|
| breakfast_room | 1167 | 640x480 | O | O | 1.0 | [0.989, 4.161] | 0.997 | 0.001 | 0/6 |
| complete_kitchen | 1211 | 640x480 | O | O | 1.0 | [1.265, 8.103] | 0.998 | 0.0013 | 0/6 |
| green_room | 1442 | 640x480 | O | O | 0.99 | [0.981, 6.225] | 0.998 | 0.0009 | 0/6 |
| grey_white_room | 1493 | 640x480 | O | O | 0.988 | [1.054, 5.892] | 0.999 | 0.0008 | 0/6 |
| kitchen | 1517 | 640x480 | O | O | 1.0 | [1.366, 6.62] | 0.999 | 0.0015 | 0/6 |
| morning_apartment | 920 | 640x480 | O | O | 1.0 | [0.583, 3.413] | 0.996 | 0.0008 | 0/6 |
| staircase | 1149 | 640x480 | O | O | 1.0 | [1.065, 6.631] | 0.997 | 0.0015 | 0/6 |
| thin_geometry | 395 | 640x480 | O | O | 0.911 | [0.576, 3.316] | 0.999 | 0.0008 | 0/6 |
| whiteroom | 1676 | 640x480 | O | O | 0.964 | [1.446, 7.575] | 0.999 | 0.0015 | 0/6 |

## scannetpp  — status: ok, 248 sequences

| Sequence | Frames | Resolution | Depth | Pose | Depth valid ratio | Depth range (m) | mv_inlier | mv_median(m) | Read failures |
|---|---|---|---|---|---|---|---|---|---|
| 3f1e1610de | 7767 | 640x480 | O | O | 1.0 | [0.354, 5.578] | 0.406 | 0.102 | 0/6 |
| 4ea827f5a1 | 5953 | 640x480 | O | O | 1.0 | [0.434, 2.027] | 0.419 | 0.0659 | 0/6 |
| 5dd2b849be | 9415 | 640x480 | O | O | 1.0 | [0.673, 7.785] | 0.706 | 0.1167 | 0/6 |
| 6855e1ac32 | 13097 | 640x480 | O | O | 1.0 | [0.372, 3.238] | 0.585 | 0.1193 | 0/6 |
| 88627b561e | 12095 | 640x480 | O | O | 1.0 | [0.338, 7.965] | 0.476 | 0.1707 | 0/6 |
| 9460c8889d | 8585 | 640x480 | O | O | 1.0 | [1.388, 8.539] | 0.448 | 0.2289 | 0/6 |
| ab046f8faf | 4392 | 640x480 | O | O | 1.0 | [0.247, 6.496] | 0.289 | 0.2391 | 0/6 |
| ab6983ae6c | 9042 | 640x480 | O | O | 1.0 | [0.602, 6.375] | 0.283 | 0.2569 | 0/6 |
| e01b287af5 | 4218 | 640x480 | O | O | 1.0 | [0.411, 1.795] | 0.739 | 0.038 | 0/6 |
| e8ea9b4da8 | 7651 | 640x480 | O | O | 1.0 | [0.557, 12.664] | 0.467 | 0.1238 | 0/6 |
| eee7eef8e5 | 8047 | 640x480 | O | O | 1.0 | [0.633, 12.984] | 0.637 | 0.0956 | 0/6 |
| ef69d58016 | 8022 | 640x480 | O | O | 1.0 | [0.542, 4.418] | 0.514 | 0.0931 | 0/6 |

## kitti  — status: ok, 22 sequences

| Sequence | Frames | Resolution | Depth | Pose | Depth valid ratio | Depth range (m) | mv_inlier | mv_median(m) | Read failures |
|---|---|---|---|---|---|---|---|---|---|
| 00 | 4541 | 1241x376 | X | O | - | - | - | - | 0/6 |
| 01 | 1101 | 1241x376 | X | O | - | - | - | - | 0/6 |
| 06 | 1101 | 1226x370 | X | O | - | - | - | - | 0/6 |
| 08 | 4071 | 1226x370 | X | O | - | - | - | - | 0/6 |
| 09 | 1591 | 1226x370 | X | O | - | - | - | - | 0/6 |
| 10 | 1201 | 1226x370 | X | O | - | - | - | - | 0/6 |
| 13 | 3281 | 1241x376 | X | X | - | - | - | - | 0/6 |
| 16 | 1731 | 1241x376 | X | X | - | - | - | - | 0/6 |
| 18 | 1801 | 1241x376 | X | X | - | - | - | - | 0/6 |
| 19 | 4981 | 1241x376 | X | X | - | - | - | - | 0/6 |
| 20 | 831 | 1241x376 | X | X | - | - | - | - | 0/6 |
| 21 | 2721 | 1241x376 | X | X | - | - | - | - | 0/6 |

## dl3dv  — status: ok, 9 sequences

| Sequence | Frames | Resolution | Depth | Pose | Depth valid ratio | Depth range (m) | mv_inlier | mv_median(m) | Read failures |
|---|---|---|---|---|---|---|---|---|---|
| 02267acf6fb98de36173bf4e7db9734c8c421dcb | 357 | 960x540 | X | O | - | - | - | - | 0/6 |
| 0238de14089be825251ca9a7c91c471a941bde76 | 341 | 960x540 | X | O | - | - | - | - | 0/6 |
| 05cd8f26e146d8fee12e1f393ba17fd76c3de796 | 332 | 960x540 | X | O | - | - | - | - | 0/6 |
| 077339a1f609c142d7988dcda4f890a88ff8ab3f | 337 | 960x540 | X | O | - | - | - | - | 0/6 |
| 086736c55127909088cfba10a7a8cf300604723c | 2 | 960x540 | X | O | - | - | - | - | 0/2 |
| 0ec879405fe1a7a393876fed993657e0f7dda7fa | 334 | 960x540 | X | O | - | - | - | - | 0/6 |
| 14452271416631599c6e7a2362b2c5330e08fbf0 | 352 | 960x540 | X | O | - | - | - | - | 0/6 |
| 1881f3837a7e28b96a43fa87b9cc5a406104c776 | 339 | 960x540 | X | O | - | - | - | - | 0/6 |
| 18ae5d387baba346017f225c7661c885ab4ce1ef | 349 | 960x540 | X | O | - | - | - | - | 0/6 |

## ycb_multitrack  — status: ok, 16 sequences

| Sequence | Frames | Resolution | Depth | Pose | Depth valid ratio | Depth range (m) | mv_inlier | mv_median(m) | Read failures |
|---|---|---|---|---|---|---|---|---|---|
| YCBMultiTrack-Real/005_tomato_soup_can | 1420 | 640x480 | O | O | 0.938 | [0.297, 8.043] | 0.869 | 0.0192 | 0/6 |
| YCBMultiTrack-Real/005_tomato_soup_can_0 | 1181 | 640x480 | O | O | 0.849 | [0.208, 7.553] | 0.962 | 0.0067 | 0/6 |
| YCBMultiTrack-Real/005_tomato_soup_can_0 | 1587 | 640x480 | O | O | 0.972 | [0.524, 9.243] | 0.902 | 0.0153 | 0/6 |
| YCBMultiTrack-Real/006_mustard_bottle | 1816 | 640x480 | O | O | 0.949 | [0.331, 8.975] | 0.901 | 0.0165 | 0/6 |
| YCBMultiTrack-Real/006_mustard_bottle_01 | 1366 | 640x480 | O | O | 0.731 | [0.155, 8.043] | 0.87 | 0.0093 | 0/6 |
| YCBMultiTrack-Real/006_mustard_bottle_01 | 1342 | 640x480 | O | O | 0.869 | [0.215, 8.847] | 0.941 | 0.0075 | 0/6 |
| YCBMultiTrack-Real/006_mustard_bottle_01 | 1769 | 640x480 | O | O | 0.854 | [0.21, 8.043] | 0.911 | 0.0112 | 0/6 |
| YCBMultiTrack-Real/010_potted_meat_can | 1419 | 640x480 | O | O | 0.973 | [0.511, 8.723] | 0.916 | 0.0117 | 0/6 |
| YCBMultiTrack-Real/021_bleach_cleanser | 1561 | 640x480 | O | O | 0.954 | [0.358, 8.847] | 0.916 | 0.0135 | 0/6 |
| YCBMultiTrack-Real/021_bleach_cleanser_0 | 1537 | 640x480 | O | O | 0.833 | [0.167, 7.94] | 0.932 | 0.007 | 0/6 |
| YCBMultiTrack-Sim/env0_019_pitcher_base | 501 | 640x480 | O | O | 1.0 | [0.451, 10.54] | 0.998 | 0.0 | 0/6 |
| YCBMultiTrack-Sim/env2_072a_toy_airplane | 701 | 640x480 | O | O | 1.0 | [0.451, 10.54] | 0.995 | 0.0 | 0/6 |
