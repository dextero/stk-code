#!/usr/bin/env python3
"""
Create a SuperTuxKart driver kart with a friend's billboard face from a
single front-facing photo.

Requires:
    pip install pillow

Optional (for automatic background removal and face-centered cropping):
    pip install rembg opencv-python-headless

Example:
    python3 tools/make_friend_kart.py \
        --name "Alex" \
        --photo alex.jpg \
        --base-kart /path/to/supertuxkart/data/karts/tux \
        --output /path/to/supertuxkart/data/karts/friend_alex
"""

import argparse
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional, Tuple

try:
    from PIL import Image, ImageDraw, ImageFilter, ImageOps
except ImportError:
    print(
        "Error: Pillow is required. Install it with: pip install pillow",
        file=sys.stderr,
    )
    sys.exit(1)


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug or "friend"


def detect_face_box(img: Image.Image) -> Optional[Tuple[int, int, int, int]]:
    """Return (x, y, w, h) of the largest detected face using OpenCV if installed."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None

    rgb = np.array(img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    cascade_path = os.path.join(
        cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
    )
    if not os.path.exists(cascade_path):
        return None

    detector = cv2.CascadeClassifier(cascade_path)
    faces = detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
    )
    if len(faces) == 0:
        return None

    # Pick the largest face in the photo
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    return int(x), int(y), int(w), int(h)


def crop_to_head(img: Image.Image, pad_scale: float = 1.65) -> Image.Image:
    """Crop a square region centered on the face (or image center as fallback)."""
    w, h = img.size
    face = detect_face_box(img)

    if face is not None:
        fx, fy, fw, fh = face
        cx = fx + fw / 2.0
        # Shift slightly upward so hair/forehead are included
        cy = fy + fh * 0.45
        side = max(fw, fh) * pad_scale
    else:
        cx = w / 2.0
        cy = h / 2.0
        side = min(w, h)

    side = min(side, float(w), float(h))
    left = max(0.0, min(w - side, cx - side / 2.0))
    top = max(0.0, min(h - side, cy - side / 2.0))
    return img.crop((int(left), int(top), int(left + side), int(top + side)))


def remove_background(img: Image.Image, use_rembg: bool, oval_mask: bool) -> Image.Image:
    """Convert the cropped portrait into a transparent RGBA head cutout."""
    rgba = img.convert("RGBA")

    if use_rembg and not oval_mask:
        try:
            from rembg import remove as rembg_remove

            out = rembg_remove(rgba)
            if isinstance(out, Image.Image):
                return out.convert("RGBA")
        except ImportError:
            print(
                "Note: 'rembg' not installed; using oval face cutout mask "
                "(install 'rembg' for AI background removal).",
                file=sys.stderr,
            )

    # Check if the input already has meaningful transparency
    alpha_extrema = rgba.getchannel("A").getextrema()
    if alpha_extrema[0] < 250 and not oval_mask:
        return rgba

    # Fallback: clean oval cutout centered on the head
    w, h = rgba.size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    margin_x = int(w * 0.10)
    margin_y = int(h * 0.05)
    draw.ellipse((margin_x, margin_y, w - margin_x, h - margin_y), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=max(1, w // 128)))
    rgba.putalpha(mask)
    return rgba


def trim_and_pad_square(img: Image.Image, target_size: int) -> Image.Image:
    """Trim transparent margins and fit into a centered square RGBA canvas."""
    rgba = img.convert("RGBA")
    bbox = rgba.getbbox()
    if bbox:
        rgba = rgba.crop(bbox)

    w, h = rgba.size
    side = max(w, h)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(rgba, ((side - w) // 2, (side - h) // 2), rgba)
    return canvas.resize((target_size, target_size), Image.Resampling.LANCZOS)


def process_face_photo(
    photo_path: Path,
    face_out: Path,
    icon_out: Optional[Path],
    minimap_out: Optional[Path],
    resolution: int,
    use_rembg: bool,
    oval_mask: bool,
) -> None:
    with Image.open(photo_path) as raw:
        img = ImageOps.exif_transpose(raw)
        cropped = crop_to_head(img)
        cutout = remove_background(cropped, use_rembg=use_rembg, oval_mask=oval_mask)
        final_face = trim_and_pad_square(cutout, resolution)

    face_out.parent.mkdir(parents=True, exist_ok=True)
    final_face.save(face_out, format="PNG")

    if icon_out is not None:
        final_face.resize((128, 128), Image.Resampling.LANCZOS).save(
            icon_out, format="PNG"
        )
    if minimap_out is not None:
        final_face.resize((64, 64), Image.Resampling.LANCZOS).save(
            minimap_out, format="PNG"
        )


def update_kart_xml(
    kart_xml_path: Path,
    display_name: str,
    face_filename: str,
    icon_filename: str,
    minimap_filename: str,
    size: str,
    offset: str,
    position: Optional[str],
    bone: Optional[str],
    group: Optional[str],
) -> None:
    tree = ET.parse(kart_xml_path)
    root = tree.getroot()

    root.set("name", display_name)
    root.set("icon-file", icon_filename)
    root.set("minimap-icon-file", minimap_filename)
    if group:
        root.set("groups", group)

    face_elem = root.find("face-billboard")
    if face_elem is None:
        face_elem = ET.SubElement(root, "face-billboard")

    face_elem.set("file", face_filename)
    face_elem.set("size", size)
    face_elem.set("offset", offset)
    if position:
        face_elem.set("position", position)
    elif "position" in face_elem.attrib:
        del face_elem.attrib["position"]
    if bone:
        face_elem.set("bone", bone)
    elif "bone" in face_elem.attrib:
        del face_elem.attrib["bone"]

    ET.indent(tree, space="  ")
    tree.write(kart_xml_path, encoding="utf-8", xml_declaration=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a SuperTuxKart driver kart with a billboard face from a photo."
    )
    parser.add_argument("--name", required=True, help="Display name of the friend (e.g. 'Alex').")
    parser.add_argument("--photo", required=True, type=Path, help="Path to a front-facing photo.")
    parser.add_argument(
        "--base-kart",
        type=Path,
        help="Path to an existing STK kart directory (containing kart.xml) to clone.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output directory for the new kart (or output PNG path when using --face-only).",
    )
    parser.add_argument(
        "--face-only",
        action="store_true",
        help="Only generate the transparent face PNG without cloning a base kart.",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help="Square texture resolution for the face billboard PNG (default: 512).",
    )
    parser.add_argument(
        "--size",
        default="0.75 0.75",
        help="Billboard world size 'width height' (default: '0.75 0.75').",
    )
    parser.add_argument(
        "--offset",
        default="0 -0.15 0",
        help="Billboard offset 'x y z' relative to head/hat anchor (default: '0 -0.15 0').",
    )
    parser.add_argument(
        "--position",
        default=None,
        help="Optional explicit anchor position 'x y z' in kart space.",
    )
    parser.add_argument(
        "--bone",
        default=None,
        help="Optional bone name to attach to (defaults to kart's <hat> bone).",
    )
    parser.add_argument(
        "--group",
        default=None,
        help="Optional kart group override in kart.xml (e.g. 'standard').",
    )
    parser.add_argument(
        "--no-rembg",
        action="store_true",
        help="Skip rembg background removal even if installed.",
    )
    parser.add_argument(
        "--oval-mask",
        action="store_true",
        help="Force a soft oval cutout mask around the face.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output kart directory if it already exists.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.photo.is_file():
        print(f"Error: Photo not found: {args.photo}", file=sys.stderr)
        return 1

    ident = f"friend_{slugify(args.name)}"

    if args.face_only:
        out_png = args.output if args.output else Path(f"{ident}_face.png")
        process_face_photo(
            photo_path=args.photo,
            face_out=out_png,
            icon_out=None,
            minimap_out=None,
            resolution=args.resolution,
            use_rembg=not args.no_rembg,
            oval_mask=args.oval_mask,
        )
        print(f"Created face billboard PNG: {out_png}")
        return 0

    if args.base_kart is None:
        print(
            "Error: --base-kart is required unless --face-only is set.",
            file=sys.stderr,
        )
        return 1

    base_xml = args.base_kart / "kart.xml"
    if not base_xml.is_file():
        print(f"Error: Base kart directory missing kart.xml: {args.base_kart}", file=sys.stderr)
        return 1

    out_dir = args.output if args.output else args.base_kart.parent / ident
    if out_dir.exists():
        if not args.overwrite:
            print(
                f"Error: Output directory already exists: {out_dir} (pass --overwrite to replace).",
                file=sys.stderr,
            )
            return 1
        shutil.rmtree(out_dir)

    shutil.copytree(args.base_kart, out_dir)

    # Use unique filenames per kart so MaterialManager's basename cache never collides.
    face_filename = f"{ident}_face.png"
    icon_filename = f"{ident}_icon.png"
    minimap_filename = f"{ident}_minimap.png"

    process_face_photo(
        photo_path=args.photo,
        face_out=out_dir / face_filename,
        icon_out=out_dir / icon_filename,
        minimap_out=out_dir / minimap_filename,
        resolution=args.resolution,
        use_rembg=not args.no_rembg,
        oval_mask=args.oval_mask,
    )

    update_kart_xml(
        kart_xml_path=out_dir / "kart.xml",
        display_name=args.name,
        face_filename=face_filename,
        icon_filename=icon_filename,
        minimap_filename=minimap_filename,
        size=args.size,
        offset=args.offset,
        position=args.position,
        bone=args.bone,
        group=args.group,
    )

    print(f"Created friend kart '{args.name}' at: {out_dir}")
    print(f"  Face billboard: {face_filename}")
    print(f"  Kart XML:       {out_dir / 'kart.xml'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
