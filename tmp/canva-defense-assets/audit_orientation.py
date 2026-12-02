from hashlib import sha256
from io import BytesIO
from pathlib import Path
import posixpath
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image, ImageDraw

NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def related(doc, part):
    folder, name = posixpath.split(part)
    rel = posixpath.join(folder, "_rels", name + ".rels")
    if rel not in doc.namelist():
        return {}
    return {node.attrib["Id"]: posixpath.normpath(posixpath.join(folder, node.attrib["Target"].lstrip("/"))) if not node.attrib["Target"].startswith("/") else node.attrib["Target"][1:] for node in ET.fromstring(doc.read(rel))}


def read_images(doc):
    ppart = "ppt/presentation.xml"
    presentation = ET.fromstring(doc.read(ppart))
    rels = related(doc, ppart)
    slide_ids = [node.attrib["{"+NS["r"]+"}id"] for node in presentation.findall("p:sldIdLst/p:sldId", NS)]
    for num, slide_id in enumerate(slide_ids, 1):
        part = rels[slide_id]
        slide = ET.fromstring(doc.read(part))
        rels2 = related(doc, part)
        for xml in slide.findall(".//p:pic", NS):
            blip = xml.find("p:blipFill/a:blip", NS)
            path = rels2.get(blip.attrib.get("{"+NS["r"]+"}embed"))
            if not path:
                continue
            name = xml.find("p:nvPicPr/p:cNvPr", NS).attrib
            xc = xml.find("p:spPr/a:xfrm", NS)
            bounds = xc.find("a:off", NS).attrib
            dims = xc.find("a:ext", NS).attrib
            crop = xml.find("p:blipFill/a:srcRect", NS)
            yield num, part, path, name, xc.attrib, bounds, dims, crop.attrib if crop is not None else {}, doc.read(path)


def appearance(img, xc, crop):
    w, h = img.size
    box = (round(w * int(crop.get("l",0))/100000), round(h * int(crop.get("t",0))/100000), round(w * (1-int(crop.get("r",0))/100000)), round(h * (1-int(crop.get("b",0))/100000)))
    img = img.crop(box)
    if xc.get("flipH") in ("1", "true"):
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if xc.get("flipV") in ("1", "true"):
        img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    return img.rotate(-int(xc.get("rot", 0))/60000, expand=True)


if __name__ == "__main__":
    tiles = []
    with ZipFile(sys.argv[1]) as doc:
        for num, part, path, name, xc, bounds, dims, crop, data in read_images(doc):
            img = Image.open(BytesIO(data)).convert("RGB")
            print(num, part, path, name, xc, bounds, dims, crop, img.size, sha256(data).hexdigest()[:14])
            disp = appearance(img, xc, crop)
            disp.thumbnail((270, 220))
            tile = Image.new("RGB", (300,255), "white")
            tile.paste(disp, ((300-disp.width)//2, 0))
            ImageDraw.Draw(tile).text((8,228), f"Slide {num} | {Path(path).name} | id={name['id']}", fill="black")
            tiles.append(tile)
    if len(sys.argv) > 2:
        sheet = Image.new("RGB",(1200, 255*((len(tiles)+3)//4)),"#dddddd")
        for i, tile in enumerate(tiles):
            sheet.paste(tile, (i%4*300,i//4*255))
        sheet.save(sys.argv[2])
