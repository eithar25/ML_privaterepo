"""Tests for GUI discovery, JSON safety and chart data, not model performance."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from api.results import catalog, locate, model_key, records


class GuiResults(unittest.TestCase):
    def test_real_snapshot_catalog(self):
        root = Path(__file__).resolve().parents[1] / "outputs/tables"
        data = catalog(root, [])
        cards = {(x["task"], x["key"]): x for x in data["models"]}
        self.assertTrue(cards["regression", "catboost"]["best"])
        self.assertTrue(cards["classification", "xgboost"]["best"])
        self.assertTrue(cards["classification", "logistic_regression"]["tuned"])
        self.assertTrue(any(x["source"].endswith("catboost_regression_trials_full.csv") for x in data["searches"]))
        self.assertFalse(data["warnings"])

    def test_artifact_aliases(self):
        for original, task, expected in [
            ("classification_logistic_regression_tuned", "classification", "logistic_regression"),
            ("catboost_regression_best", "regression", "catboost"),
            ("xgboost_classification_best", "classification", "xgboost"),
            ("regression_svr_rbf_tuned", "regression", "svr_rbf"),
        ]:
            self.assertEqual(model_key(original, task), expected)

    def test_flat_output_and_train_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nested = root / "models/classification"
            nested.mkdir(parents=True)
            pd.DataFrame([{"model": "classification_logistic_regression_tuned", "train_ROC_AUC": .8}]).to_csv(nested / "train_scores_classification.csv", index=False)
            pd.DataFrame([{"model":"logistic_regression","config":"tuned","val_ROC_AUC": .7}]).to_csv(root / "baseline_vs_tuned_classification.csv", index=False)
            data = catalog(root, [])
            card = data["models"][0]
            self.assertEqual(card["key"], "logistic_regression")
            self.assertEqual(card["train"][0]["data"]["train_ROC_AUC"], .8)
            self.assertTrue(card["tuned"])
            self.assertEqual(locate(root, "models/classification/baseline_vs_tuned_classification.csv"), root / "baseline_vs_tuned_classification.csv")
            self.assertIsNone(locate(root, "../../etc/passwd"))

    def test_saved_final_results_endpoints(self):
        from fastapi.testclient import TestClient
        from api import main
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            c = root / "models/classification"
            c.mkdir(parents=True)
            pd.DataFrame([{"model": "classification_logistic_regression_tuned", "selected": True, "val_ROC_AUC": .8, "test_ROC_AUC": .7}]).to_csv(c/"final_test_results_classification.csv", index=False)
            pd.DataFrame({"pred_0":[4,1],"pred_1":[2,3]}).to_csv(c/"confusion_matrix_test_selected.csv")
            chosen = {"classification": {"model": "classification_logistic_regression_tuned","rule":"highest validation ROC-AUC","validation":{"val_ROC_AUC":.8},"test":{"test_ROC_AUC":.7}}}
            (root/"models/selected_models.json").write_text(json.dumps(chosen))
            with patch.object(main, "TAB", root):
                client=TestClient(main.app)
                self.assertEqual(client.get("/api/selected").json(),chosen)
                self.assertTrue(client.get("/api/status").json()["final_test"]["classification"])
                self.assertEqual(client.get("/api/tables/final_test_results_classification.csv").json()[0]["test_ROC_AUC"],.7)
                self.assertEqual(client.get("/api/tables/confusion_matrix_test_selected.csv").json()[1]["pred_1"],3)

    def test_plot_data(self):
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        from src.plot_export import export_figure
        with tempfile.TemporaryDirectory() as directory:
            fig, ax=plt.subplots()
            ax.plot([1,2,3],[4,5,6])
            ax.scatter([1,2],[3,4])
            path=Path(directory)/"plot.json"
            export_figure(fig,path)
            result=json.loads(path.read_text())
            self.assertEqual(result["panels"][0]["series"][0]["points"][1], {"x":2.0,"y":5.0})
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
