"""Synthetic live history checks; start on port 8001 with Vite on port 5174."""

from contextlib import asynccontextmanager

from receipt_browser_app import create_browser_app
from test_receipt_api import Explainer

from integritree.services import experiment_paper


class ResearchExplainer(Explainer):
    def explain(self, features, ids, analysis_id):
        values = super().explain(features, ids, analysis_id)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        for value in values:
            path = self.cache_root / f"{value['model']}.svg"
            path.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
            value["waterfall_path"] = str(path)
        return values


def create_history_app():
    app = create_browser_app()
    original = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application):
        async with original(application):
            application.state.research.explanation_factory = ResearchExplainer
            convert = experiment_paper.convert_pdf
            experiment_paper.convert_pdf = lambda *args: b"%PDF-1.4\nsynthetic\n%%EOF"
            try:
                yield
            finally:
                experiment_paper.convert_pdf = convert

    app.router.lifespan_context = lifespan
    return app
