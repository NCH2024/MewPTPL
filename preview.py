"""Internal, headless layout check. It has no Windows hooks or input backend."""

import asyncio
import os
import shutil
import socket
from pathlib import Path

import flet as ft
import uvicorn
from playwright.async_api import async_playwright

from ui.app import build


class Preview:
    @staticmethod
    def windows():
        return {}

    class Hooks:
        def __init__(self, runtime):
            pass

        def start(self):
            pass

        def close(self):
            pass


async def capture():
    folder = Path(__file__).parent / "docs" / "screenshots"
    folder.mkdir(parents=True, exist_ok=True)
    ready = asyncio.Event()
    errors = []

    async def main(page):
        nonlocal current
        current = await build(page, Preview(), preview=True)
        ready.set()

    current = None
    app = ft.app(main, export_asgi_app=True)
    server = uvicorn.Server(
        uvicorn.Config(app, log_level="error", ws="websockets-sansio")
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with async_playwright() as pw:
                browser = await pw.chromium.launch(
                    executable_path=shutil.which("chromium"), headless=True
                )
                page = await browser.new_page(viewport={"width": 380, "height": 780})
                page.on("pageerror", lambda err: errors.append(str(err)))
                page.on(
                    "requestfailed", lambda req: print(req.url, req.failure, flush=True)
                )
                page.on(
                    "console",
                    lambda msg: (
                        print(msg.type, msg.text[:250], flush=True)
                        if msg.type == "error"
                        else None
                    ),
                )
                if assets := os.getenv("MEW_WEB_ASSETS"):
                    root = Path(assets)
                    kit = root / "canvaskit-wasm/bin/full"

                    async def serve(route):
                        filename = route.request.url.rsplit("/", 1)[-1]
                        headers = {"Access-Control-Allow-Origin": "*"}
                        if filename == "canvaskit.js":
                            script = (
                                kit / filename
                            ).read_text() + "\nexport default CanvasKitInit;"
                            await route.fulfill(
                                body=script,
                                headers=headers,
                                content_type="application/javascript",
                            )
                        elif filename == "canvaskit.wasm":
                            await route.fulfill(
                                path=kit / filename,
                                headers=headers,
                                content_type="application/wasm",
                            )
                        else:
                            await route.fulfill(
                                path=root
                                / "roboto-fontface/fonts/roboto/Roboto-Regular.woff2",
                                headers=headers,
                                content_type="font/woff2",
                            )

                    await page.route(
                        "https://www.gstatic.com/flutter-canvaskit/**", serve
                    )
                    await page.route("https://fonts.gstatic.com/**", serve)
                await page.goto(f"http://127.0.0.1:{port}", timeout=12000)
                await asyncio.wait_for(ready.wait(), 25)
                for i, name in enumerate(
                    ["home", "record", "no-go-zone", "model", "home-light"]
                ):
                    if i == 4:
                        current.model.dark.value = False
                        await current.theme(None)
                    await page.mouse.click(47 + 95 * (i % 4), 738)
                    await page.mouse.move(2, 2)
                    await page.wait_for_timeout(900)
                    if current.nav.selected_index != i % 4 or errors:
                        raise RuntimeError(f"{name}: {errors or 'Tab not selected'}")
                    await page.screenshot(path=folder / f"{name}.png")
                await browser.close()
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, 5)


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(capture(), 55))
