# MediaPipe task models (not included)

Step 1 (`pipelines/01_extract_keypoints.sh`) expects three MediaPipe Tasks model bundles here:

- `face_landmarker.task`
- `pose_landmarker.task`
- `hand_landmarker.task`

Download them from the official MediaPipe pages (Face Landmarker, Pose Landmarker, Hand Landmarker) listed in the main
README and keep their original licence notices. The SHA-256 hashes of the files used for the released State Farm features
are listed in `data/README.md`; check yours with `shasum -a 256 models/*.task` (macOS) or `sha256sum models/*.task` (Linux).
