"""Independent float64 implementation; conventions in evaluation/README.md.

SSIM: Wang et al., TIP 2004; VIF: Sheikh/Bovik, TIP 2006;
Qabf: Xydeas/Petrovic, Electronics Letters 2000. No fused GT assumed.
"""
import numpy as np
from scipy.ndimage import convolve1d

PROTOCOL = 'c2rf-gray12-v1'
METRICS = ('EN', 'SD', 'SF', 'MI', 'AG', 'CC', 'SCD', 'SSIM', 'VIF', 'Qabf', 'MSE', 'PSNR')
DIRECTIONS = {key: ('lower' if key == 'MSE' else 'higher') for key in METRICS}


def entropy(image):
    h = np.bincount(image.astype(np.uint8).ravel(), minlength=256)
    p = h[h > 0] / image.size
    return float(-np.sum(p * np.log2(p)))


def mutual_information(left, right):
    bins = left.astype(np.int64).ravel() * 256 + right.astype(np.int64).ravel()
    joint = np.bincount(bins, minlength=65536).reshape(256, 256) / left.size
    independent = joint.sum(0)[None, :] * joint.sum(1)[:, None]
    use = joint > 0
    return float(np.sum(joint[use] * np.log2(joint[use] / independent[use])))


def correlation(a, b):
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / den) if den > 1e-12 else 0.


def gaussian_valid(image, size, sigma):
    if min(image.shape) < size:
        raise ValueError('Image too small for %d-pixel valid Gaussian window.' % size)
    x = np.arange(size) - size // 2
    kernel = np.exp(-x * x / (2 * sigma * sigma))
    kernel /= kernel.sum()
    result = convolve1d(convolve1d(image, kernel, axis=0), kernel, axis=1)
    r = size // 2
    return result[r:-r, r:-r]


def ssim_pair(a, b):
    ma, mb = gaussian_valid(a, 11, 1.5), gaussian_valid(b, 11, 1.5)
    va = np.maximum(gaussian_valid(a * a, 11, 1.5) - ma ** 2, 0)
    vb = np.maximum(gaussian_valid(b * b, 11, 1.5) - mb ** 2, 0)
    covariance = gaussian_valid(a * b, 11, 1.5) - ma * mb
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float(np.mean((2 * ma * mb + c1) * (2 * covariance + c2) /
                         ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))))


def vif_pair(reference, fused):
    numerator, denominator = 0., 0.
    for level, size in enumerate((17, 9, 5, 3)):
        if level:
            reference = gaussian_valid(reference, size, size / 5)[::2, ::2]
            fused = gaussian_valid(fused, size, size / 5)[::2, ::2]
        ma = gaussian_valid(reference, size, size / 5)
        mb = gaussian_valid(fused, size, size / 5)
        va = np.maximum(gaussian_valid(reference ** 2, size, size / 5) - ma ** 2, 0)
        vb = np.maximum(gaussian_valid(fused ** 2, size, size / 5) - mb ** 2, 0)
        covariance = gaussian_valid(reference * fused, size, size / 5) - ma * mb
        gain = covariance / (va + 1e-10)
        noise = vb - gain * covariance
        flat_a, flat_b = va < 1e-10, vb < 1e-10
        gain[flat_a] = 0
        noise[flat_a] = vb[flat_a]
        va[flat_a] = 0
        gain[flat_b], noise[flat_b] = 0, 0
        negative = gain < 0
        noise[negative], gain[negative] = vb[negative], 0
        noise = np.maximum(noise, 1e-10)
        numerator += np.log1p(gain ** 2 * va / (noise + 2.)).sum()
        denominator += np.log1p(va / 2.).sum()
    return float(numerator / denominator) if denominator > 1e-10 else 0.


def sobel(image):
    dx = convolve1d(convolve1d(image, [-1., 0., 1.], axis=1), [1., 2., 1.], axis=0)
    dy = convolve1d(convolve1d(image, [-1., 0., 1.], axis=0), [1., 2., 1.], axis=1)
    return np.hypot(dx, dy), np.mod(np.arctan2(dy, dx), np.pi)


def qabf(fused, a, b):
    gf, af = sobel(fused)
    numerator, denominator = 0., 0.
    for source in (a, b):
        gs, angles = sobel(source)
        maximum = np.maximum(gs, gf)
        strength = np.divide(np.minimum(gs, gf), maximum, out=np.ones_like(gs), where=maximum > 1e-12)
        delta = np.abs(angles - af)
        orientation = 1 - np.minimum(delta, np.pi - delta) / (np.pi / 2)
        quality = (0.9994 / (1 + np.exp(-15 * (strength - 0.5))) *
                   0.9879 / (1 + np.exp(-22 * (orientation - 0.8))))
        numerator += (quality * gs).sum()
        denominator += gs.sum()
    return float(numerator / denominator) if denominator > 1e-12 else 0.


def compute_metrics(fused, visible, infrared):
    arrays = (fused, visible, infrared)
    if any(x.ndim != 2 or x.shape != fused.shape or not np.isfinite(x).all() for x in arrays):
        raise ValueError('Expected finite, shape-matched two-dimensional images.')
    if min(fused.shape) < 41:
        raise ValueError('Four-scale valid-window VIF requires both dimensions >= 41.')
    if any(x.min() < 0 or x.max() > 255 or not np.equal(x, np.round(x)).all() for x in arrays):
        raise ValueError('Metrics require integer-valued 8-bit images in [0, 255].')
    f, a, b = (x.astype(np.float64) for x in arrays)
    dy, dx = np.gradient(f)
    mse = float((np.mean((f - a) ** 2) + np.mean((f - b) ** 2)) / 2)
    result = {'EN': entropy(fused), 'SD': float(f.std()),
              'SF': float(np.sqrt(np.mean(np.diff(f, axis=0) ** 2) + np.mean(np.diff(f, axis=1) ** 2))),
              'MI': mutual_information(fused, visible) + mutual_information(fused, infrared),
              'AG': float(np.mean(np.sqrt((dx * dx + dy * dy) / 2))),
              'CC': (correlation(f, a) + correlation(f, b)) / 2,
              'SCD': correlation(f - b, a) + correlation(f - a, b),
              'SSIM': (ssim_pair(f, a) + ssim_pair(f, b)) / 2,
              'VIF': vif_pair(a, f) + vif_pair(b, f), 'Qabf': qabf(f, a, b),
              'MSE': mse, 'PSNR': float(min(120., 10 * np.log10(255 ** 2 / max(mse, 6.5025e-8))))}
    if not all(np.isfinite(v) for v in result.values()):
        raise FloatingPointError('Non-finite metric; refusing to silently skip a case.')
    return result
