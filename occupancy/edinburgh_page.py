"""Автономный разбор одного офиса из тех же шаблона и чисел, что в приложении."""
from __future__ import annotations

from pathlib import Path

from .edinburgh_check import encoded

WEB = Path(__file__).parent / "web"


def export_html(data, path: Path):
    fragment = (WEB / "templates/edinburgh.html").read_text("utf8")
    style = (WEB / "static/css/edinburgh.css").read_text("utf8")
    script = (WEB / "static/js/edinburgh.js").read_text("utf8")
    values = encoded(data).replace("<", "\\u003c")
    page = """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>Один офис в Эдинбурге | Простор</title>
<style>
body{margin:0;background:#f4f6fb;color:#1c2946;font-family:"Segoe UI",Arial,sans-serif}
main{max-width:1120px;margin:auto;padding:0 24px 32px}
.top{display:flex;align-items:center;justify-content:space-between;gap:10px;margin:20px 0;font-size:15px;color:#536481}
.top div{display:flex;align-items:center;gap:13px}
.top b{font-size:22px;color:#1b2646;letter-spacing:-.04em}
.top small{color:#00675d;background:#dfefef;padding:6px 12px;border-radius:20px;font-size:14px;font-weight:600}
@media(max-width:650px){main{padding:0 10px 15px}.top{margin:12px 2px}.top span{display:none}}
""" + style + """</style>
</head>
<body>
<main>
<div class="top"><div><b>Простор</b><span>Проверка на открытых данных</span></div><small>Работает офлайн</small></div>
<noscript>Откройте документ в браузере с включённым JavaScript. Подключение к сети не требуется.</noscript>
""" + fragment + """</main>
<script id="office-data" type="application/json">""" + values + """</script>
<script>
""" + script + """</script>
</body>
</html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf8", newline="\n")
