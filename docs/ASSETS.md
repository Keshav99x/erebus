# External assets

No datasets, annotations, trained models, cached predictions or result files are distributed here. Obtain any external materials from their authorized sources and follow their licenses and access terms. No license for third-party assets is granted by this repository.

## Existing source adapters

`prepare-data` expects the following local inputs relative to the workspace:

```text
UnSwarm/
  dataset/
    instance_version/
      instances_train_trashcan.json
      instances_val_trashcan.json
      train/                         source images
      val/                           source images
    yolov8n.pt                       separately supplied pretrained initializer
  Underwater Trash.v9i.yolov8/
    train/{images,labels}/
    valid/{images,labels}/
    test/{images,labels}/
```

The second adapter is specific to an external export's class IDs, including exclusion of its undefined class. Other exports require explicit ontology verification and adapter changes; do not silently relabel an unrelated dataset. Source group extraction also assumes the documented video/source filename conventions in `erebus/data.py`.

Preparation writes `data/processed/underwater_v1/` with image links/copies, YOLO labels, `dataset.yaml`, annotation `manifest.jsonl`, label-free `pool.jsonl`, audit and preparation records. None are tracked. Image, annotation and checkpoint hashes must match their recorded provenance.

## Models and cached replay

`configs/baseline.yaml` expects a local initializer and a prepared dataset. Training writes a checkpoint plus its run/lineage record under the chosen artifact directory. Model paths in the example configs are placeholders for that local workflow, not downloadable repository contents. `infer` can instead use an explicitly supplied local model with `--model`.

The cooperative replay requires a completed compatible training checkpoint and prepared dataset. Budget comparisons consume a completed replay's `observations.json` together with its sibling run/metric records and original model/data provenance. Channel comparisons consume a completed budget run including `run.json`, `metrics.json`, `selections.jsonl` and `packets.bin`, plus the referenced observation/model/data assets. Copying only an observations JSON is insufficient.

Default cache directories reflect the local reference workflow. To create new runs, use explicit `--cache`, `--budget-run` and configuration paths as shown in [usage](USAGE.md). Do not edit recorded hashes to make incompatible assets pass validation.

## Files that remain local

Raw/prepared data, labels/manifests, train/validation/test sample lists, pretrained/trained weights, inference media, prediction caches, packet journals, report exports, machine/environment audits, credentials, application notes and work logs all remain outside the published tree. Tests generate small synthetic fixtures in temporary directories and do not ship real image/annotation samples.
