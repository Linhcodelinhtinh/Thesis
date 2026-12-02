from copy import copy
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

from PIL import Image, ImageChops

from audit_orientation import read_images

source, destination = map(Path, sys.argv[1:])
references = {
    "ppt/media/image7.png": Path("docs/thesis/latex/figures/tai-lap-chai-cong-bo.png"),
    "ppt/media/image8.png": Path("docs/thesis/latex/figures/tai-lap-chai-replay.png"),
}
with ZipFile(source) as original:
    placements = [(n, p, transform) for n, _, p, _, transform, *_ in read_images(original) if p in references]
    assert sorted((n, p) for n, p, _ in placements) == [(9, "ppt/media/image7.png"), (9, "ppt/media/image8.png"), (25, "ppt/media/image7.png"), (25, "ppt/media/image8.png")]
    assert all(not t for _, _, t in placements)
    changed = {}
    for image_name, source_file in references.items():
        raw = original.read(image_name)
        assert raw == source_file.read_bytes()
        image = Image.open(BytesIO(raw)).convert("RGB")
        output = BytesIO()
        image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(output, format="PNG")
        changed[image_name] = output.getvalue()
    with destination.open("xb") as stream, ZipFile(stream, "w") as result:
        for item in original.infolist():
            result.writestr(copy(item), changed.get(item.filename, original.read(item.filename)))
    with ZipFile(destination) as result:
        assert result.testzip() is None
        assert original.namelist() == result.namelist()
        assert {n for n in original.namelist() if original.read(n) != result.read(n)} == set(changed)
        for name in references:
            expected = Image.open(BytesIO(original.read(name))).convert("RGB").transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            actual = Image.open(BytesIO(result.read(name))).convert("RGB")
            assert not ImageChops.difference(expected, actual).getbbox()
print("Verified both images on slides 9 and 25: horizontal mirror only, same source pixels and slide geometry.")
