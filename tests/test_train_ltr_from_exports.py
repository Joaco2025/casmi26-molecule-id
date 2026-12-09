import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from train_ltr_from_exports import link_companions  # noqa: E402


def test_link_companions_links_everything_but_the_ranker_files_and_never_touches_the_source(tmp_path):
    src = tmp_path / 'src'
    (src / 'topn_ranker').mkdir(parents=True)
    for name, text in [('model.txt', 'old'), ('features.json', '{}'), ('frag.json', 'f'), ('prior.json', 'p'),
                       ('topn_ranker/model.txt', 'first stage')]:
        (src / name).write_text(text)
    dst = tmp_path / 'dst'
    dst.mkdir()
    done = link_companions(src, dst, skip=('model.txt', 'features.json', 'prior.json'))
    assert sorted(done) == ['frag.json', 'topn_ranker/model.txt']
    assert (dst / 'frag.json').read_text() == 'f' and (dst / 'topn_ranker' / 'model.txt').read_text() == 'first stage'
    assert not (dst / 'model.txt').exists() and not (dst / 'prior.json').exists()
    assert (dst / 'frag.json').samefile(src / 'frag.json')                 # a hard link: no extra disk
    assert (src / 'model.txt').read_text() == 'old'
    with pytest.raises(FileExistsError):
        link_companions(src, dst, skip=('model.txt', 'features.json', 'prior.json'))
