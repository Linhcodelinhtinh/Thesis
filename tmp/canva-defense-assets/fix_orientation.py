from copy import copy
from io import BytesIO
from pathlib import Path
import re
import subprocess
import sys
from zipfile import ZipFile

from PIL import Image, ImageChops

from audit_orientation import appearance, read_images


source, revised = map(Path, sys.argv[1:])
e2 = Path("experiments/evaluation")
without_halt = e2 / "xvla_e2_f1_mem_on_20261122/episodes/T1_F1_mem-on_unseen_state1/agentview_image.mp4"
with_halt = e2 / "xvla_e2_f1_halt_h3_20261123/episodes/T1_F1_mem-on-halt-hold-fused_unseen_state1/agentview_image.mp4"
frames = {3: [(without_halt, 130), (without_halt, 165)],
          13: [(with_halt, 120), (with_halt, 130)]}
refs = {
    2: ["nhap-nhang-t3-1.png", "nhap-nhang-t3-3.png"],
    9: ["tai-lap-chai-cong-bo.png", "tai-lap-chai-replay.png"],
    25: ["tai-lap-chai-cong-bo.png", "tai-lap-chai-replay.png"],
}
figures = Path("docs/thesis/latex/figures")


def decode(data):
    return Image.open(BytesIO(data)).convert("RGB")


def equal_pixels(a, b):
    return a.size == b.size and not ImageChops.difference(a, b).getbbox()


with ZipFile(source) as original:
    images = list(read_images(original))
    seen = {n: 0 for n in frames | refs}
    changes = {}
    canonical = {}
    for num, part, path, name, transform, bounds, dims, crop, data in images:
        if num in refs:
            ref = figures / refs[num][seen[num]]
            assert data == ref.read_bytes() and not transform and not crop, (num, path, ref)
        elif num in frames:
            video, frame = frames[num][seen[num]]
            raw = subprocess.run(
                ["ffmpeg", "-v", "error", "-nostdin", "-i", str(video), "-vf",
                 f"select=eq(n\\,{frame})", "-frames:v", "1", "-f", "image2pipe",
                 "-vcodec", "png", "-"],
                check=True, capture_output=True,
            ).stdout
            raw_image = decode(raw)
            assert equal_pixels(raw_image, decode(data)) and not crop, (num, frame, path)
            upright = raw_image.transpose(Image.Transpose.ROTATE_180)
            canonical[(num, name["id"])] = upright
            if num == 3:
                assert transform == {"rot": "10800000"} and equal_pixels(appearance(decode(data), transform, crop), upright)
            else:
                assert not transform
            buffer = BytesIO()
            upright.save(buffer, format="PNG")
            changes[path] = buffer.getvalue()
            print(f"Slide {num} | frame {frame} | matched original recording; packed upright at 180 degrees")
        else:
            assert num in {1, 7}, (num, path)
        if num in seen:
            seen[num] += 1

    assert seen == {n: 2 for n in frames | refs}, seen
    slide3 = next(part for num, part, *_ in images if num == 3)
    changes[slide3], matches = re.subn(rb' rot="10800000"', b"", original.read(slide3))
    assert matches == 2 and len(changes) == 5
    with revised.open("xb") as output, ZipFile(output, "w") as updated:
        for item in original.infolist():
            updated.writestr(copy(item), changes.get(item.filename, original.read(item.filename)))
    with ZipFile(revised) as updated:
        assert updated.testzip() is None
        assert updated.namelist() == original.namelist()
        assert {n for n in original.namelist() if original.read(n) != updated.read(n)} == set(changes)
        for num, _, path, name, transform, _, _, crop, raw in read_images(updated):
            key = (num, name["id"])
            if key in canonical:
                assert not transform and not crop and equal_pixels(decode(raw), canonical[key]), (num, path)
print("All 10 robot photo placements checked. Only 4 raster images and the 2 former rotations on slide 3 were changed.")
