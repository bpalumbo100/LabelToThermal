# label4x6

Finds the shipping label on a letter-size (8.5x11) PDF or scan, crops it, turns it upright and saves a 4x6 PDF for a thermal label printer.

## Install (once)

```
pip install pymupdf opencv-python-headless numpy
```

(Python 3.9+. On a Mac, use `pip3` / `python3` if `pip` / `python` aren't found.)

## Use

```
python label4x6.py label.pdf                    # -> label_4x6.pdf next to it
python label4x6.py a.pdf b.pdf c.pdf -o today.pdf   # several labels, one file to print
python label4x6.py scan.jpg                     # scans/photos of a full page also work
python label4x6.py                              # no arguments: opens a file picker, then opens the result
```

Print the output at **100% / "Actual size"** on 4x6 stock, not "Fit to page".

## What it handles

- Labels with or without a border (USPS, UPS and FedEx-style layouts).
- Labels placed sideways or upside down on the page. They are turned upright using the PDF's text direction. If the PDF has no text layer, the embedded image's orientation is used, and failing that, the side the big tracking barcode is on.
- Sheets with two labels: you get two 4x6 pages. Pages with no label, such as packing slips or instruction pages, are skipped.
- Instructions, receipts, "FOLD HERE / CUT HERE" lines and QR drop-off codes next to the label are left out.
- PDFs are cropped as vectors, so barcodes stay sharp. Scans are cleaned up to pure black and white, so grey paper doesn't print as a dither pattern.

## Options

| Option | What it does |
|---|---|
| `-o out.pdf` | Output file. With several inputs, combines them into this one file. |
| `--region top` | Picks the label in part of the page: `top`, `bottom`, `left`, `right`, `top-left`, and so on. |
| `--region 0.5,0.5,4.5,6.5` | Crops this exact box instead, in inches from the top-left corner. |
| `--rotate 90` | Forces the turn: 90 = counter-clockwise, 270 = clockwise, 180 = upside down. |
| `--single` | Takes only one label per page. |
| `--margin 0.05` | White margin in inches. |
| `--no-upscale` | Shrinks the label to fit but never enlarges it. |
| `--size 100x150mm` | Uses a different label size (default `4x6`). |
| `--bw` | PDFs: rasterizes at 300 dpi in pure black and white (helps faint scanned PDFs). |
| `--open` | Opens the result when done. |
| `--debug` / `-v` | Saves a PNG showing what was detected, and prints the candidate scores. |

If a page gives the wrong area, run it with `--debug` and look at the `_detect.png` file. `--region` or an exact box will fix that page.
