"""Blend fused luminance toward the midpoint of aligned source luminances."""
import argparse
from pathlib import Path
import cv2
import numpy as np

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fused', type=Path, required=True)
    p.add_argument('--source_root', type=Path, required=True)
    p.add_argument('--destination', type=Path, required=True)
    p.add_argument('--alpha', type=float, required=True)
    a = p.parse_args()
    if not 0 <= a.alpha <= 0.1:
        p.error('alpha must be in [0, 0.1]')
    paths = sorted(a.fused.glob('*.png'))
    if not paths:
        raise ValueError('No fused PNG files')
    a.destination.mkdir(parents=True, exist_ok=True)
    for path in paths:
        fused = cv2.imread(str(path), cv2.IMREAD_COLOR)
        vi = cv2.imread(str(a.source_root/'vi'/path.name), cv2.IMREAD_GRAYSCALE)
        ir = cv2.imread(str(a.source_root/'ir'/path.name), cv2.IMREAD_GRAYSCALE)
        if fused is None or vi is None or ir is None or fused.shape[:2] != vi.shape or vi.shape != ir.shape:
            raise ValueError(f'Missing or unaligned pair: {path.name}')
        ycc = cv2.cvtColor(fused, cv2.COLOR_BGR2YCrCb)
        target = (vi.astype(np.float32)+ir.astype(np.float32))/2
        ycc[:,:,0] = np.clip(np.rint((1-a.alpha)*ycc[:,:,0].astype(np.float32)+a.alpha*target),0,255).astype(np.uint8)
        if not cv2.imwrite(str(a.destination/path.name),cv2.cvtColor(ycc,cv2.COLOR_YCrCb2BGR)):
            raise OSError(path.name)
    print('Processed',len(paths),'pairs')

if __name__ == '__main__':
    main()
