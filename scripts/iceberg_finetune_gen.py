"""Fine-tune ICEBERG's fragment generator (ms-pred FragGNN) from the MassSpecGym checkpoint on an in-instrument
dataset written by scripts/build_iceberg_tims.py + MAGMa (jobs/casmi_iceberg_tims_data.slurm). ms-pred's own
train_gen.py can only resume a run, not start from foreign weights; this keeps its data pipeline and model and only
changes the initialisation. Reports the held-out loss of the starting checkpoint first (the in-instrument gap) and
then of the fine-tuned one.

  iceberg_finetune_gen.py --data data/artifacts/iceberg_tims_X --init <msg>/gen/best.ckpt --save-dir runs/J/gen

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
    from ms_pred.iceberg import dag_data, gen_model
    from ms_pred.iceberg.train_gen import build_gen_magma_map
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--split', default=None, help='default: <data>/split.tsv')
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
    model = gen_model.FragGNN.load_from_checkpoint(args.init, map_location='cpu')
    model.learning_rate = args.lr
    h = model.hparams
    proc = dag_data.TreeProcessor(pe_embed_k=h['pe_embed_k'], root_encode=h['root_encode'], add_hs=h['add_hs'],
                                  embed_elem_group=h['embed_elem_group'])
    magma = data / 'magma_outputs' / 'magma_tree.hdf5'
    name_to_json = build_gen_magma_map(magma)

    def loader(idx, shuffle):
        ds = dag_data.GenDataset(df.iloc[idx], magma_h5=magma, magma_map=name_to_json, num_workers=args.workers,
                                 tree_processor=proc)
        return ds, DataLoader(ds, num_workers=args.workers, collate_fn=ds.get_collate_fn(), shuffle=shuffle,
                              batch_size=args.batch_size, persistent_workers=args.workers > 0,
                              multiprocessing_context='spawn' if args.workers > 0 else None)

    tds, tl = loader(tr, True)
    vds, vl = loader(va, False)
    print(f'train {len(tds)} / val {len(vds)} spectra with MAGMa trees', flush=True)
    ckpt = ModelCheckpoint(monitor='val_loss', dirpath=save, filename='best', save_last=True)
    trainer = pl.Trainer(accelerator='gpu' if args.gpu else 'cpu', devices=1 if args.gpu else 'auto',
                         max_epochs=args.epochs, gradient_clip_val=5, gradient_clip_algorithm='value',
                         callbacks=[EarlyStopping(monitor='val_loss', patience=3), ckpt], logger=False,
                         limit_train_batches=args.limit_train_batches, num_sanity_val_steps=0)
    before = trainer.validate(model, vl, verbose=False)[0]
    print(f'val_loss of the starting checkpoint: {before}', flush=True)
    # keep the starting checkpoint's declared conditions (MassSpecGym: [M+H]+/[M+Na]+, Orbitrap/QTOF)
    model.set_supported_conditions(list(h.get('supported_adducts') or ['[M+H]+', '[M+Na]+']),
                                   list(h.get('supported_instruments') or ['Orbitrap', 'QTOF']))
    trainer.fit(model, tl, vl)
    best = gen_model.FragGNN.load_from_checkpoint(ckpt.best_model_path, map_location='cpu')
    after = trainer.validate(best, vl, verbose=False)[0]
    print(f'val_loss of the fine-tuned checkpoint: {after}', flush=True)
    (save / 'result.json').write_text(json.dumps({'before': before, 'after': after, 'best': ckpt.best_model_path,
                                                  'train': len(tds), 'val': len(vds), 'args': vars(args)}, indent=1))


if __name__ == '__main__':
    main()
