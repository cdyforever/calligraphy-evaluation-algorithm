# -*- coding: utf-8 -*-
"""
Download model files from GitHub Release into calligraphy_evaluation/models/.

Usage:
    python download_models.py
"""
import os
import sys
import urllib.request

REPO = "cdyforever/calligraphy-evaluation-algorithm"
VERSION = "v1.0"
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "calligraphy_evaluation", "models")

FILES = [
    "charmodel.onnx",
    "stroke_match.onnx",
    "stroke_extract_prior.onnx",
    "orient.onnx",
    "trajectory.onnx",
    "detect.caffemodel",
    "detect.prototxt",
    "sr.caffemodel",
    "sr.prototxt",
]

BASE_URL = "https://github.com/{}/releases/download/{}/".format(REPO, VERSION)


def download(name):
    dst = os.path.join(MODEL_DIR, name)
    if os.path.exists(dst):
        print("[skip] {} already exists".format(name))
        return
    url = BASE_URL + name
    print("[get ] {}".format(url))

    def progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            percent = min(100, downloaded * 100 // total_size)
            sys.stdout.write("\r       {} / {} MB ({}%)".format(
                downloaded // 1048576, total_size // 1048576, percent))
            sys.stdout.flush()

    try:
        urllib.request.urlretrieve(url, dst, reporthook=progress)
        print("\r[done] {}{}".format(name, " " * 40))
    except Exception as e:
        if os.path.exists(dst):
            os.remove(dst)
        print("\n[fail] {}: {}".format(name, e))


if __name__ == "__main__":
    os.makedirs(MODEL_DIR, exist_ok=True)
    for f in FILES:
        download(f)
    print("All models are ready.")
