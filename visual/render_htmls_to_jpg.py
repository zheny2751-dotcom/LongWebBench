#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import asyncio
import contextlib
import http.server
import socket
import socketserver
import threading
from pathlib import Path
from typing import List, Tuple, Optional
from urllib.parse import quote

from PIL import Image, ImageFile

from playwright.async_api import async_playwright, TimeoutError as PWTimeoutError
from playwright._impl._errors import TargetClosedError

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True


def find_html_files(input_dir: Path) -> List[Path]:
    exts = {".html", ".htm"}
    files: List[Path] = []
    for p in input_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            files.append(p)
    files.sort()
    return files


def compute_out_base(html_path: Path, input_dir: Path, output_dir: Path) -> Path:
    rel = html_path.relative_to(input_dir)
    # base name; actual output may be .jpg or .png
    return (output_dir / rel).with_suffix(".jpg")


def safe_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", errors="replace")


# -----------------------------
# Local HTTP server
# -----------------------------
class QuietHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


@contextlib.contextmanager
def run_static_server(root_dir: Path, host: str = "127.0.0.1") -> Tuple[str, int]:
    port = _find_free_port(host)
    handler_cls = lambda *args, **kwargs: QuietHTTPRequestHandler(  # noqa: E731
        *args, directory=str(root_dir), **kwargs
    )
    httpd = ThreadingHTTPServer((host, port), handler_cls)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        yield host, port
    finally:
        httpd.shutdown()
        httpd.server_close()
        th.join(timeout=2)


def path_to_http_url(html_path: Path, input_dir: Path, host: str, port: int) -> str:
    rel = html_path.relative_to(input_dir).as_posix()
    rel_enc = "/".join(quote(seg) for seg in rel.split("/"))
    return f"http://{host}:{port}/{rel_enc}"


# -----------------------------
# Stability CSS
# -----------------------------
STABILITY_CSS = """
*,
*::before,
*::after{
  animation-duration: 0.001s !important;
  animation-iteration-count: 1 !important;
  transition-duration: 0s !important;
  transition-delay: 0s !important;
  caret-color: transparent !important;
}
html{ scroll-behavior: auto !important; }
"""


async def _trigger_lazy_load(page):
    h = await page.evaluate("() => Math.max(document.body.scrollHeight, document.documentElement.scrollHeight)")
    steps = 10 if h > 3000 else 4
    for i in range(steps):
        y = int(h * (i + 1) / steps)
        await page.evaluate("(yy) => window.scrollTo(0, yy)", y)
        await page.wait_for_timeout(120)
    await page.evaluate("() => window.scrollTo(0, document.body.scrollHeight)")
    await page.wait_for_timeout(180)
    await page.evaluate("() => window.scrollTo(0, 0)")
    await page.wait_for_timeout(200)


async def _settle_page(page, timeout_ms: int, extra_wait_ms: int, scroll_lazyload: bool):
    try:
        await page.wait_for_load_state("networkidle", timeout=min(timeout_ms, 30_000))
    except PWTimeoutError:
        pass

    try:
        await page.evaluate("""() => (document.fonts && document.fonts.ready) ? document.fonts.ready : Promise.resolve()""")
    except Exception:
        pass

    try:
        await page.evaluate(
            """() => Promise.all(
                Array.from(document.images || []).map(img => {
                    if (img.complete) return Promise.resolve();
                    return new Promise(res => {
                        img.addEventListener('load', res, {once:true});
                        img.addEventListener('error', res, {once:true});
                    });
                })
            )"""
        )
    except Exception:
        pass

    if scroll_lazyload:
        try:
            await _trigger_lazy_load(page)
        except Exception:
            pass

    if extra_wait_ms > 0:
        await page.wait_for_timeout(extra_wait_ms)

    try:
        await page.evaluate("""() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))""")
    except Exception:
        pass


async def _get_scroll_height(page) -> int:
    h = await page.evaluate("() => Math.max(document.body.scrollHeight, document.documentElement.scrollHeight)")
    return int(h)


def _stitch_pngs(png_paths: List[Path]) -> Image.Image:
    imgs = [Image.open(p).convert("RGB") for p in png_paths]
    W = max(im.width for im in imgs)
    H = sum(im.height for im in imgs)
    canvas = Image.new("RGB", (W, H))
    y = 0
    for im in imgs:
        canvas.paste(im, (0, y))
        y += im.height
        im.close()
    return canvas


def _save_png(canvas: Image.Image, out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG", compress_level=6)


def _save_jpg(canvas: Image.Image, out_jpg: Path, quality: int) -> None:
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, format="JPEG", quality=quality, optimize=True)


def _resize_to_max_dim(im: Image.Image, max_dim: int) -> Image.Image:
    W, H = im.size
    m = max(W, H)
    if m <= max_dim:
        return im
    scale = max_dim / float(m)
    new_w = max(1, int(W * scale))
    new_h = max(1, int(H * scale))
    return im.resize((new_w, new_h), Image.LANCZOS)


async def _screenshot_full_or_tiled_onefile(
    page,
    out_base: Path,  # .../name.jpg used as base
    tmp_dir: Path,
    jpeg_quality: int,
    max_fullpage_height: int,
    tile_overlap_px: int,
    max_tiles: int,
    max_jpeg_dim: int,
    also_make_jpg_from_png: bool,
    jpg_from_png_quality: int,
) -> Tuple[str, Path]:
    """
    Output policy:
      - If height <= max_fullpage_height: 1x JPG (full_page)
      - Else tiled stitch:
          - If stitched dim <= max_jpeg_dim: 1x JPG
          - Else: 1x PNG (full size)
                + optionally: 1x JPG (scaled to max_jpeg_dim)
    """
    scroll_h = await _get_scroll_height(page)

    if scroll_h <= max_fullpage_height:
        out_jpg = out_base.with_suffix(".jpg")
        await page.screenshot(path=str(out_jpg), type="jpeg", quality=jpeg_quality, full_page=True)
        return f"full_page_jpg(height={scroll_h})", out_jpg

    tmp_dir.mkdir(parents=True, exist_ok=True)
    pngs: List[Path] = []

    viewport_h = int(await page.evaluate("() => window.innerHeight"))
    step = max(1, viewport_h - tile_overlap_px)

    await page.evaluate("() => window.scrollTo(0, 0)")
    await page.wait_for_timeout(120)

    y = 0
    idx = 0
    while y < scroll_h and idx < max_tiles:
        idx += 1
        await page.evaluate("(yy) => window.scrollTo(0, yy)", y)
        await page.wait_for_timeout(140)

        png_path = tmp_dir / f"tile_{idx:05d}.png"
        await page.screenshot(path=str(png_path), type="png", full_page=False)
        pngs.append(png_path)

        y += step
        scroll_h = await _get_scroll_height(page)

    canvas = _stitch_pngs(pngs)
    W, H = canvas.size

    if max(W, H) <= max_jpeg_dim:
        out_jpg = out_base.with_suffix(".jpg")
        _save_jpg(canvas, out_jpg, quality=jpeg_quality)
        mode = f"tiled_jpg(height={H}, width={W}, tiles={idx}, step={step})"
        final_path = out_jpg
    else:
        out_png = out_base.with_suffix(".png")
        _save_png(canvas, out_png)

        mode = f"tiled_png(height={H}, width={W}, tiles={idx}, step={step})"
        final_path = out_png

        if also_make_jpg_from_png:
            # scaled preview JPG (still one file)
            scaled = _resize_to_max_dim(canvas, max_jpeg_dim)
            out_jpg = out_base.with_suffix(".jpg")
            _save_jpg(scaled, out_jpg, quality=jpg_from_png_quality)
            if scaled is not canvas:
                scaled.close()
            mode += f" + scaled_jpg(max_dim={max_jpeg_dim})"

    canvas.close()

    for p in pngs:
        try:
            p.unlink()
        except Exception:
            pass
    try:
        tmp_dir.rmdir()
    except Exception:
        pass

    return mode, final_path


class BrowserManager:
    def __init__(self, playwright, viewport_w: int, viewport_h: int, launch_args: List[str], js_heap_mb: int):
        self.pw = playwright
        self.viewport_w = viewport_w
        self.viewport_h = viewport_h
        self.launch_args = launch_args[:]
        if js_heap_mb > 0:
            self.launch_args.append(f"--js-flags=--max-old-space-size={js_heap_mb}")

        self._lock = asyncio.Lock()
        self.browser = None
        self.context = None

    async def start(self):
        async with self._lock:
            if self.browser:
                return
            self.browser = await self.pw.chromium.launch(headless=True, args=self.launch_args)
            self.context = await self.browser.new_context(
                viewport={"width": self.viewport_w, "height": self.viewport_h},
                device_scale_factor=1,
            )

    async def restart(self):
        async with self._lock:
            try:
                if self.context:
                    await self.context.close()
            except Exception:
                pass
            try:
                if self.browser:
                    await self.browser.close()
            except Exception:
                pass
            self.browser = None
            self.context = None
            await self.start()

    async def new_page(self):
        if self.context is None:
            await self.start()
        try:
            return await self.context.new_page()
        except TargetClosedError:
            await self.restart()
            return await self.context.new_page()

    async def close(self):
        async with self._lock:
            try:
                if self.context:
                    await self.context.close()
            except Exception:
                pass
            try:
                if self.browser:
                    await self.browser.close()
            except Exception:
                pass
            self.browser = None
            self.context = None


async def render_once(
    bm: BrowserManager,
    url: str,
    html_path: Path,
    out_base: Path,
    debug_dir: Path,
    timeout_ms: int,
    jpeg_quality: int,
    extra_wait_ms: int,
    scroll_lazyload: bool,
    max_fullpage_height: int,
    tile_overlap_px: int,
    max_tiles: int,
    max_jpeg_dim: int,
    also_make_jpg_from_png: bool,
    jpg_from_png_quality: int,
    block_url_contains: Optional[List[str]],
) -> Tuple[bool, str, Optional[Path]]:
    debug_dir.mkdir(parents=True, exist_ok=True)
    log_path = debug_dir / "render.log"
    dbg_png_path = debug_dir / "fail.png"
    dbg_html_path = debug_dir / "page.html"

    console_lines: List[str] = []
    pageerror_lines: List[str] = []
    reqfail_lines: List[str] = []

    page = await bm.new_page()
    page.on("console", lambda msg: console_lines.append(f"[console:{msg.type}] {msg.text}"))
    page.on("pageerror", lambda exc: pageerror_lines.append(f"[pageerror] {exc}"))
    page.on(
        "requestfailed",
        lambda req: reqfail_lines.append(
            f"[requestfailed] {req.method} {req.url} | {req.failure.error_text if req.failure else 'unknown'}"
        ),
    )

    try:
        if block_url_contains:
            async def handler(route, request):
                u = request.url
                for pat in block_url_contains:
                    if pat and pat in u:
                        await route.abort()
                        return
                await route.continue_()
            await page.route("**/*", handler)

        await page.add_init_script(
            f"""
            (() => {{
                try {{
                    const css = {STABILITY_CSS!r};
                    const style = document.createElement('style');
                    style.id = '__pw_stability_css__';
                    style.textContent = css;
                    (document.head || document.documentElement).appendChild(style);
                }} catch (e) {{}}
            }})()
            """
        )

        await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
        await _settle_page(page, timeout_ms, extra_wait_ms, scroll_lazyload)

        tmp_dir = out_base.parent / (out_base.stem + "__tiles_tmp")
        mode, final_path = await _screenshot_full_or_tiled_onefile(
            page=page,
            out_base=out_base,
            tmp_dir=tmp_dir,
            jpeg_quality=jpeg_quality,
            max_fullpage_height=max_fullpage_height,
            tile_overlap_px=tile_overlap_px,
            max_tiles=max_tiles,
            max_jpeg_dim=max_jpeg_dim,
            also_make_jpg_from_png=also_make_jpg_from_png,
            jpg_from_png_quality=jpg_from_png_quality,
        )

        await page.close()
        return True, mode, final_path

    except TargetClosedError as e:
        try:
            await page.close()
        except Exception:
            pass
        await bm.restart()
        return False, f"TargetClosedError: {e} (browser restarted)", None

    except Exception as e:
        try:
            safe_write_text(dbg_html_path, await page.content())
        except Exception:
            pass
        try:
            await page.screenshot(path=str(dbg_png_path), full_page=True, type="png")
        except Exception:
            pass

        log = [f"[FAIL] {html_path}", f"[URL]  {url}", f"[EXC]  {type(e).__name__}: {e}"]
        if pageerror_lines:
            log += ["\n[Page Errors]"] + pageerror_lines[:2000]
        if reqfail_lines:
            log += ["\n[Request Failed]"] + reqfail_lines[:2000]
        if console_lines:
            log += ["\n[Console]"] + console_lines[:2000]
        safe_write_text(log_path, "\n".join(log))

        try:
            await page.close()
        except Exception:
            pass
        return False, f"{type(e).__name__}: {e} | debug: {debug_dir}", None


async def render_with_retry(*args, retries: int, **kwargs):
    last = ""
    last_path = None
    for attempt in range(1, retries + 2):
        ok, msg, out_path = await render_once(*args, **kwargs)
        if ok:
            return True, f"{msg} | attempt {attempt}", out_path
        last = msg
        last_path = out_path
    return False, f"failed after {retries+1} attempts | last: {last}", last_path


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--debug-dir", default=None)
    ap.add_argument("--only", default=None)

    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--viewport-width", type=int, default=1920)
    ap.add_argument("--viewport-height", type=int, default=1080)
    ap.add_argument("--timeout-ms", type=int, default=120_000)

    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--overwrite", action="store_true")

    ap.add_argument("--extra-wait-ms", type=int, default=300)
    ap.add_argument("--no-scroll-lazyload", action="store_true")

    ap.add_argument("--max-fullpage-height", type=int, default=32000)
    ap.add_argument("--tile-overlap-px", type=int, default=120)
    ap.add_argument("--max-tiles", type=int, default=2000)

    ap.add_argument("--max-jpeg-dim", type=int, default=65000)

    ap.add_argument("--also-make-jpg-from-png", action="store_true",
                    help="If final output is PNG (too tall), also create a scaled JPG preview.")
    ap.add_argument("--jpg-from-png-quality", type=int, default=90)

    ap.add_argument("--block-url-contains", nargs="*", default=None)
    ap.add_argument("--no-sandbox", action="store_true")
    ap.add_argument("--js-heap-mb", type=int, default=16384)
    args = ap.parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    debug_root = Path(args.debug_dir).resolve() if args.debug_dir else (output_dir / "_debug")
    debug_root.mkdir(parents=True, exist_ok=True)

    html_files = find_html_files(input_dir)
    if not html_files:
        print(f"[WARN] No HTML under: {input_dir}")
        return

    if args.only:
        cand = []
        for p in html_files:
            if p.name == args.only or p.relative_to(input_dir).as_posix() == args.only:
                cand.append(p)
        html_files = cand
        if not html_files:
            print(f"[WARN] No match for --only {args.only}")
            return

    jobs = []
    for hp in html_files:
        out_base = compute_out_base(hp, input_dir, output_dir)  # base .jpg
        if not args.overwrite:
            if out_base.with_suffix(".jpg").exists() or out_base.with_suffix(".png").exists():
                continue
        jobs.append((hp, out_base))

    print(f"[INFO] Found HTML: {len(html_files)} | To render: {len(jobs)} | Output: {output_dir}")
    if not jobs:
        print("[DONE] Nothing to do.")
        return

    sem = asyncio.Semaphore(max(1, args.concurrency))

    with run_static_server(input_dir, host="127.0.0.1") as (host, port):
        print(f"[INFO] Local server: http://{host}:{port}/ (root={input_dir})")

        launch_args = [
            "--disable-gpu",
            "--force-color-profile=srgb",
            "--disable-font-subpixel-positioning",
            "--disable-lcd-text",
            "--disable-dev-shm-usage",
        ]
        if args.no_sandbox:
            launch_args.append("--no-sandbox")

        async with async_playwright() as p:
            bm = BrowserManager(p, args.viewport_width, args.viewport_height, launch_args, args.js_heap_mb)
            await bm.start()

            async def worker(idx: int, hp: Path, out_base: Path):
                async with sem:
                    url = path_to_http_url(hp, input_dir, host, port)
                    rel = out_base.relative_to(output_dir)
                    per_debug_dir = debug_root / rel.parent / out_base.with_suffix("").name
                    per_debug_dir.mkdir(parents=True, exist_ok=True)

                    ok, msg, final_path = await render_with_retry(
                        bm,
                        url=url,
                        html_path=hp,
                        out_base=out_base,
                        debug_dir=per_debug_dir,
                        timeout_ms=args.timeout_ms,
                        jpeg_quality=args.jpeg_quality,
                        extra_wait_ms=args.extra_wait_ms,
                        scroll_lazyload=(not args.no_scroll_lazyload),
                        max_fullpage_height=args.max_fullpage_height,
                        tile_overlap_px=args.tile_overlap_px,
                        max_tiles=args.max_tiles,
                        max_jpeg_dim=args.max_jpeg_dim,
                        also_make_jpg_from_png=args.also_make_jpg_from_png,
                        jpg_from_png_quality=args.jpg_from_png_quality,
                        block_url_contains=args.block_url_contains,
                        retries=args.retries,
                    )

                    if ok:
                        out_rel = final_path.relative_to(output_dir) if final_path else rel
                        print(f"[OK]  {idx:05d} {hp.name} -> {out_rel} | {msg}")
                    else:
                        print(f"[FAIL] {idx:05d} {hp.name} -> {rel} | {msg}")

            tasks = [asyncio.create_task(worker(i, hp, out_base)) for i, (hp, out_base) in enumerate(jobs, start=1)]
            await asyncio.gather(*tasks, return_exceptions=True)

            await bm.close()

    print("[DONE]")


if __name__ == "__main__":
    asyncio.run(main())
