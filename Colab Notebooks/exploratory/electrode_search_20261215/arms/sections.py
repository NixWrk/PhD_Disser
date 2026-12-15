"""Sagittal CT sections perpendicular to the assumed arm axis, in LPS mm."""
import numpy as np
from scipy import ndimage as ndi

from sources import Record, require


def ray_lengths(body, fat, valid, axes, step=.25, count=360):
    """First subcutaneous run after <=3 mm of skin on an observed radial ray."""
    t = np.arange(0, 340, step)
    theta = 2*np.pi*np.arange(count)/count
    ij = [np.rint((t[None]*f(theta[:, None])-axis[0])/(axis[1]-axis[0])).astype(int)
          for axis, f in zip(axes, (np.cos, np.sin))]
    inside = np.ones(ij[0].shape, bool)
    for k, n in zip(ij, body.shape):
        inside &= (0 <= k) & (k < n)
        k.clip(0, n-1, out=k)
    ok = inside & valid[tuple(ij)]
    on = body[tuple(ij)] & ok
    sc = fat[tuple(ij)]
    lengths, rejected, missing = [], 0, 0
    for b, v, f in zip(on, ok, sc):
        i = int(np.argmin(b))
        stop = i + int(np.ceil(2/step))
        if i == 0 or stop > len(t) or not v[:stop].all() or b[i:stop].any():
            rejected += 1
            continue
        fat_in = f[:i][::-1]
        first = int(fat_in.argmax())
        if not fat_in[first] or first*step > 3:
            missing += 1
            continue
        lengths.append(step * int(np.argmin(np.r_[fat_in[first:], False])))
    require(len(lengths)+rejected+missing == count, "ray balance")
    return np.asarray(lengths), rejected, missing


def geometry(d):
    # The sentinel is specific to these two volumes. Check that the aperture
    # does not change along z before using it as a 2-D support.
    valid = d.ct[:, :, 0] != -3024
    require(not valid[0, 0] and valid[valid.shape[0]//2, valid.shape[1]//2]
            and np.all((d.ct != -3024) == valid[:, :, None]), "unsupported reconstruction aperture")
    d.valid = valid
    d.axes = [o + np.arange(n)*h for o, n, h in zip(d.origin, d.ct.shape, d.spacing)]
    d.lo = d.origin-d.spacing/2
    d.hi = d.lo+np.array(d.ct.shape)*d.spacing
    return dict(code=d.code, padding_body=int(np.count_nonzero(d.body & ~valid[:, :, None])),
                raw_vs_display=int(np.count_nonzero(d.initial ^ d.body)),
                added_to_domain=int(np.count_nonzero(d.domain & ~d.initial)),
                within_overlap=int(np.count_nonzero(d.inner > 1)),
                bone_fat_raw=int(np.count_nonzero(d.bone & d.fat)),
                outside_body_raw=int(np.count_nonzero((d.bone | d.fat) & ~d.body)))


def sections(d, a):
    x, y, z = d.axes
    axes = [y-a.yz[0], z-a.yz[1]]
    disk = axes[0][:, None]**2 + axes[1][None, :]**2 <= a.r**2
    full_z = d.lo[2] <= a.yz[1]-a.r and d.hi[2] >= a.yz[1]+a.r
    area = np.prod(d.spacing[1:])
    order = np.argsort(-a.sign*x)
    lateral = order[a.sign*(x[order]-a.join) >= -10]
    outer = np.flatnonzero(a.humerus.any(axis=(1, 2)))
    require(outer.size and np.all(a.sign*x[outer] > 0), "humerus laterality")
    native = a.humerus & d.valid[:, :, None]
    edge = native.any(axis=(1, 2)) & ~native[:, :, -1].any(axis=1)
    # Reject any section whose humerus touches a truncated edge in y as well.
    edge &= ~(native & ~ndi.binary_erosion(d.valid)[:, :, None]).any(axis=(1, 2))
    edge &= ~native[:, :, 0].any(axis=1)
    chosen = {"edge": order[0], "join": int(np.argmin(abs(x-a.join))),
              "first_bone": outer[0 if a.sign < 0 else -1]}
    if np.any(edge):
        chosen["first_free_bone"] = next(i for i in order if edge[i])
    for i in lateral:
        support = d.valid[i, :, None] & d.initial[i]
        if full_z and np.all(support[disk]):
            chosen["full_disk"] = i
            break
    a.chosen = chosen
    a.disk = disk
    a.truncated = int(np.count_nonzero(a.humerus[:, :, -1]))
    a.edge = d.lo[0] if a.sign < 0 else d.hi[0]
    a.yz_axes = axes
    a.disk_area = area*disk.sum()
    a.ys = np.abs(y-a.yz[0]).argmin()
    a.xs = x
    a.valid_xy = d.valid
    a.aperture = a.sign*(a.cut-x[order[np.flatnonzero(d.valid[order, a.ys])[0]]])
    a.slices = []
    for tag, i in chosen.items():
        valid = np.broadcast_to(d.valid[i, :, None], disk.shape)
        body, bone, hum = d.initial[i] & valid, d.bone[i] & valid, native[i]
        fat = d.subcut[i] & d.fat[i] & body & ~bone
        labels = ndi.label(body)[0]
        anchor = labels[a.ys, abs(axes[1]).argmin()]
        part = (labels == anchor) if anchor else np.zeros_like(body)
        # Entire visible connected component, never an assumed arm circumference.
        iy, iz = np.nonzero(part)
        by, bz = np.nonzero(hum)
        lengths, censored, missing = ray_lengths(body, fat, valid, axes)
        lens2, _, _ = ray_lengths(body, fat, valid, axes, step=.125)
        row = dict(code=d.code, side=a.side, section=tag,
                   inward_cut_mm=a.sign*(a.cut-x[i]), fov_to_cut_mm=a.sign*(a.cut-a.edge),
                   inset_mm=a.sign*(a.cut-a.join), body_observed_mm2=part.sum()*area if iy.size else None,
                   touches_upper=int(np.any(part[:, -1])),
                   touches_padding=int(np.any(part & ~ndi.binary_erosion(valid, structure=np.ones((3, 1))))),
                   visible_y_mm=(np.ptp(iy)+1)*d.spacing[1] if iy.size else None,
                   visible_z_mm=(np.ptp(iz)+1)*d.spacing[2] if iy.size else None,
                   disk_mm2=a.disk_area, disk_reconstructed_pct=100*valid[disk].mean(),
                   disk_in_body_pct=100*body[disk].mean(),
                   disk_body_disagreement=int(np.count_nonzero((d.body[i]^d.initial[i]) & disk)),
                   disk_fat_mm2=fat[disk].sum()*area, disk_bone_mm2=bone[disk].sum()*area,
                   humerus_mm2=hum.sum()*area, humerus_in_disk_mm2=hum[disk].sum()*area,
                   humerus_dy_mm=axes[0][by].mean() if by.size else None,
                   humerus_dz_mm=axes[1][bz].mean() if bz.size else None,
                   humerus_upper_voxels=a.truncated, humerus_section_upper=int(hum[:, -1].sum()),
                   excluded_rays=censored, no_layer=missing, measured_rays=len(lengths),
                   fat_q25_mm=np.percentile(lengths, 25) if lengths.size else None,
                   fat_q50_mm=np.median(lengths) if lengths.size else None,
                   fat_q75_mm=np.percentile(lengths, 75) if lengths.size else None,
                   fat_fine_q50_mm=np.median(lens2) if lens2.size else None)
        a.slices.append(row)
    return a.slices
