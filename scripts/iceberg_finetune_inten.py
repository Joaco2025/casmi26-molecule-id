"""Fine-tune ICEBERG's intensity model (ms-pred IntenGNN) from a checkpoint (default: MassSpecGym's contrastive
inten_contr) on an in-instrument dataset: fragment DAGs predicted by the (fine-tuned) generator with the true
intensities attached (ms-pred predict_gen.py + data_scripts/dag/add_dag_intens.py). No decoys are given, so the
loss is the plain spectral (cosine) loss. Reports the held-out loss before and after.

  iceberg_finetune_inten.py --data data/artifacts/iceberg_tims_X --dags runs/J/preds_inten.hdf5 \
      --init <msg>/inten_contr/best.ckpt --save-dir runs/J/inten

Runs in the ms-pred environment (PYTHONPATH=<ms-pred>/src)."""
import argparse
import json
import logging
import sys
from pathlib import Path


def main():
    import pandas as pd
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks.early_stopping import EarlyStopping
    from pytorch_lightning.callbacks.model_checkpoint import ModelCheckpoint
    from torch.utils.data import DataLoader

    import ms_pred.common as common
    from ms_pred.iceberg import dag_data, inten_model
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--split', default=None, help='default: <data>/split.tsv')
    ap.add_argument('--dags', required=True, help='predicted DAGs with intensities (add_dag_intens.py output)')
    ap.add_argument('--init', required=True)
    ap.add_argument('--save-dir', required=True)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--gpu', action='store_true')
    ap.add_argument('--limit-train-batches', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()
    save = Path(args.save_dir)
    if save.exists():
        sys.exit(f'{save} exists; refusing to overwrite')
    save.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO)
    pl.seed_everything(args.seed)
    data = Path(args.data)
    df = pd.read_csv(data / 'labels.tsv', sep='\t')
    tr, va, te = common.get_splits(df['spec'].values, args.split or str(data / 'split.tsv'))
    model = inten_model.IntenGNN.load_from_checkpoint(args.init, map_location='cpu')
    model.learning_rate = args.lr
    h = model.hparams
    proc = dag_data.TreeProcessor(pe_embed_k=h['pe_embed_k'], root_encode=h['root_encode'],
                                  binned_targs=h['binned_targs'], add_hs=h['add_hs'],
                                  embed_elem_group=h['embed_elem_group'])
    dags = Path(args.dags)
    db = common.PredSpecDB(dags)
    name_to_keys = {}
    for name in db.get_all_names():
        ces, remarks = db.get_entries(name)
        for ce, r in zip(ces, remarks):
            name_to_keys[f'{name}_collision {ce}'] = (name, ce, r)

    def loader(idx, shuffle):
        ds = dag_data.IntenDataset(df.iloc[idx], magma_h5=dags, magma_map=name_to_keys, num_workers=args.workers,
                                   tree_processor=proc)
        return ds, DataLoader(ds, num_workers=args.workers, collate_fn=ds.get_collate_fn(), shuffle=shuffle,
                              batch_size=args.batch_size, persistent_workers=args.workers > 0,
                              multiprocessing_context='spawn' if args.workers > 0 else None)

    tds, tl = loader(tr, True)
    vds, vl = loader(va, False)
    print(f'train {len(tds)} / val {len(vds)} spectra with predicted DAGs', flush=True)
    ckpt = ModelCheckpoint(monitor='val_loss', dirpath=save, filename='best', save_last=True)
    trainer = pl.Trainer(accelerator='gpu' if args.gpu else 'cpu', devices=1 if args.gpu else 'auto',
                         max_epochs=args.epochs, gradient_clip_val=5, gradient_clip_algorithm='value',
                         callbacks=[EarlyStopping(monitor='val_loss', patience=3), ckpt], logger=False,
                         limit_train_batches=args.limit_train_batches, num_sanity_val_steps=0)
    before = trainer.validate(model, vl, verbose=False)[0]
    print(f'val_loss of the starting checkpoint: {before}', flush=True)
    model.set_supported_conditions(list(h.get('supported_adducts') or ['[M+H]+', '[M+Na]+']),
                                   list(h.get('supported_instruments') or ['Orbitrap', 'QTOF']))
    trainer.fit(model, tl, vl)
    best = inten_model.IntenGNN.load_from_checkpoint(ckpt.best_model_path, map_location='cpu')
    after = trainer.validate(best, vl, verbose=False)[0]
    print(f'val_loss of the fine-tuned checkpoint: {after}', flush=True)
    (save / 'result.json').write_text(json.dumps({'before': before, 'after': after, 'best': ckpt.best_model_path,
                                                  'train': len(tds), 'val': len(vds), 'args': vars(args)}, indent=1))


if __name__ == '__main__':
    main()
