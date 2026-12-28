import numpy as np
import pandas as pd
import pydicom
import pytest
import torch

from bleed import CLASSES, data, evaluate, heatmap, model as M, synthetic, train


@pytest.fixture(scope="session")
def root(tmp_path_factory):
    return synthetic.make_dataset(tmp_path_factory.mktemp("rsna"), n_patients=30, slices=4, size=64)


@pytest.fixture(scope="session")
def prepared(root, tmp_path_factory):
    labels = data.load_labels(root / "stage_2_train.csv")
    patients = data.scan_patient_ids(root / "stage_2_train", labels.index, workers=2)
    table = labels.join(data.choose_patients(patients, 25), how="inner")
    cache = tmp_path_factory.mktemp("cache") / "images.npy"
    return data.build_cache(root / "stage_2_train", table, 64, cache, workers=2), cache


def test_labels_pivot_with_duplicates(root):
    raw = pd.read_csv(root / "stage_2_train.csv")
    assert raw["ID"].duplicated().any()
    labels = data.load_labels(root / "stage_2_train.csv")
    assert list(labels.columns) == CLASSES
    assert len(labels) == 120 and labels.index.is_unique and not labels.isna().any().any()
    assert (labels["any"] == labels[CLASSES[1:]].max(axis=1)).all()
    for image in labels.index[:20]:
        for c in CLASSES:
            want = raw.loc[raw["ID"] == f"{image}_{c}", "Label"].iloc[0]
            assert labels.loc[image, c] == want


def test_window_values():
    hu = np.array([-1000, 0, 40, 80, 3000])
    np.testing.assert_allclose(data.window(hu, 40, 80), [0, 0, 0.5, 1, 1])


@pytest.mark.parametrize("wrapped", [False, True])
def test_hounsfield_round_trip(tmp_path, wrapped):
    hu = np.round(synthetic.head(["subdural"], 64)).clip(-1000, 3000)
    synthetic.write_dicom(tmp_path / "a.dcm", hu, "p", wrapped=wrapped)
    np.testing.assert_allclose(data.to_hounsfield(pydicom.dcmread(tmp_path / "a.dcm")), hu)


def test_load_slice_shape_and_channels(tmp_path):
    synthetic.write_dicom(tmp_path / "a.dcm", np.full((64, 64), 40.0), "p")
    img = data.load_slice(tmp_path / "a.dcm", 32)
    assert img.shape == (32, 32, 3) and img.dtype == np.uint8
    # 40 HU is the middle of the brain and soft-tissue windows, 0.3 of the blood window
    np.testing.assert_allclose(img[16, 16] / 255, [0.5, 0.3, 0.5], atol=0.01)


def test_patient_ids_match_headers(root):
    labels = data.load_labels(root / "stage_2_train.csv")
    got = data.scan_patient_ids(root / "stage_2_train", labels.index, workers=2)
    assert len(got) == 120 and got.nunique() == 30
    assert got["ID_000000009"] == "ID_p00002"  # four slices per patient


def test_saved_patient_ids_are_found_but_competition_folder_is_not_searched(tmp_path):
    ids = pd.Series({"ID_a": "ID_1", "ID_b": "ID_2"}, name="patient")
    for folder in ("competitions/rsna", "notebooks/me/step-1"):
        (tmp_path / folder).mkdir(parents=True)
    data.save_patient_ids(ids[:1], tmp_path / "competitions/rsna/patient_ids.csv")
    assert data.load_patient_ids(tmp_path, skip=("competitions",)) is None
    data.save_patient_ids(ids, tmp_path / "notebooks/me/step-1/patient_ids.csv")
    assert data.load_patient_ids(tmp_path, skip=("competitions",)).to_dict() == ids.to_dict()


def test_split_keeps_patients_apart(prepared):
    table, _ = prepared
    tr, va = data.split_by_patient(table)
    assert not set(tr["patient"]) & set(va["patient"])
    assert len(tr) + len(va) == len(table) and len(va) > 0


def test_cache_skips_unreadable_and_keeps_order(root, prepared):
    table, cache = prepared
    images = np.load(cache, mmap_mode="r")
    for image in table.index[[0, 7, -1]]:
        want = data.load_slice(root / "stage_2_train" / f"{image}.dcm", 64)
        np.testing.assert_array_equal(images[table.loc[image, "row"]], want)
    assert "ID_000000000" not in table.index


def test_metrics_against_known_answers():
    y = np.array([0, 0, 1, 1])
    assert evaluate.auc(y, np.array([0.1, 0.4, 0.35, 0.8])) == pytest.approx(0.75)
    assert evaluate.log_loss(y, np.full(4, 0.5)) == pytest.approx(np.log(2))
    assert np.isnan(evaluate.auc(np.zeros(4), np.arange(4)))


def test_no_interval_with_too_few_patients():
    val = pd.DataFrame(0.0, index=range(40), columns=CLASSES)
    val["patient"] = [f"p{i // 2}" for i in range(40)]
    val.loc[:19, "any"] = 1       # 10 patients
    val.loc[:3, "epidural"] = 1   # 2 patients
    probs = np.random.default_rng(0).random((40, 6))
    m = evaluate.metrics_table(val, probs, val)
    assert m.loc["any", "auc_low"] < m.loc["any", "auc"] < m.loc["any", "auc_high"]
    assert not np.isnan(m.loc["epidural", "auc"]) and np.isnan(m.loc["epidural", "auc_low"])


def test_heatmap_equals_grad_cam():
    torch.manual_seed(0)
    model = M.build_model(pretrained=False).eval()
    images = torch.randint(0, 256, (2, 64, 64, 3), dtype=torch.uint8)
    probs, cams = M.predict_with_heatmaps(model, images)
    assert probs.shape == (2, 6) and cams.shape == (2, 6, 64, 64)
    # textbook Grad-CAM with gradients, for output 3
    kept = {}

    def keep(module, inputs, output):
        output.retain_grad()
        kept["a"] = output

    hook = model.layer4.register_forward_hook(keep)
    model(M.normalize(images))[:, 3].sum().backward()
    hook.remove()
    a = kept["a"]
    cam = (a.grad.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True).relu().detach()
    cam = torch.nn.functional.interpolate(cam, size=(64, 64), mode="bilinear")[:, 0]
    cam = cam / cam.amax((1, 2), keepdim=True).clamp(min=1e-6)
    torch.testing.assert_close(cams[:, 3], cam, atol=1e-3, rtol=1e-3)


def test_augment_keeps_shape_and_moves_pixels():
    x = torch.rand(4, 3, 32, 32)
    out = train.augment(x)
    assert out.shape == x.shape and not torch.equal(out, x)


def test_train_evaluate_save(prepared, tmp_path):
    table, cache = prepared
    tr, va = data.split_by_patient(table)
    model = M.build_model(pretrained=False)
    probs, history = train.fit(model, tr, va, cache, torch.device("cpu"), epochs=2,
                               batch_size=16, workers=0)
    assert probs.shape == (len(va), 6) and np.isfinite(probs).all()
    metrics = evaluate.metrics_table(va, probs, tr)
    evaluate.save_results(tmp_path / "r", metrics, history, data.class_counts(tr, va), va,
                          probs, {"image_size": 64})
    text = "".join(p.read_text() for p in (tmp_path / "r").glob("*.*")
                   if p.suffix in (".csv", ".json"))
    assert "ID_" not in text  # no image names or patient IDs leave the notebook

    M.save_checkpoint(tmp_path / "model.pt", model, {"image_size": 64})
    again, config = M.load_checkpoint(tmp_path / "model.pt")
    assert config == {"image_size": 64}
    images = torch.from_numpy(np.load(cache)[va["row"].to_numpy()])
    np.testing.assert_allclose(M.predict_with_heatmaps(again, images)[0].numpy(), probs, atol=1e-4)
    assert heatmap.save_examples(again, va, cache, probs, tmp_path / "h", torch.device("cpu")) > 0


def test_demo_app(tmp_path):
    import app
    model = M.build_model(pretrained=False).eval()
    run = app.make_predictor(model, 64)
    (path, target), *_ = app.example_files()
    rows, gray, heat = run(path, target)
    assert [r[0] for r in rows] == CLASSES
    assert gray.shape == (64, 64) and heat.shape == (64, 64, 3)
    for quick in (True, False):  # the page must say so if the weights are only a test
        M.save_checkpoint(tmp_path / "m.pt", model, {"image_size": 64, "quick_test": quick})
        page = str(app.build(tmp_path / "m.pt").get_config_file())
        assert ("predictions mean nothing" in page) == quick
