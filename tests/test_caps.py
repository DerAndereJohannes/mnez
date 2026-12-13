import pytest

from mnez import caps


def _bvef(path, ref=(23, 90)):
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?><Electrodes defaults="false">'
        "<Electrode><Name>GND</Name><Theta>90</Theta><Phi>90</Phi><Radius>1</Radius></Electrode>"
        f"<Electrode><Name>REF</Name><Theta>{ref[0]}</Theta><Phi>{ref[1]}</Phi><Radius>1</Radius></Electrode>"
        "<Electrode><Name>Fp1</Name><Theta>-90</Theta><Phi>-72</Phi><Radius>1</Radius><Number>1</Number></Electrode>"
        "<Electrode><Name>Cz</Name><Theta>0</Theta><Phi>0</Phi><Radius>1</Radius><Number>2</Number></Electrode>"
        "</Electrodes>"
    )
    return path


@pytest.mark.parametrize(
    "ref, name", [((23, 90), "FCz"), ((-23, -90), "FCz"), ((90, 0), "REF")]
)
def test_read_bvef(tmp_path, ref, name):
    montage = caps.read_bvef(_bvef(tmp_path / "cap.bvef", ref))
    assert montage.ch_names == ["GND", name, "Fp1", "Cz"]
    positions = montage.get_positions()["ch_pos"]
    assert (
        positions["Cz"][2] > 0 and positions["Fp1"][1] > 0 and positions["Fp1"][0] < 0
    )
    assert caps._hardware_numbers(tmp_path / "cap.bvef") == {"Fp1": 1, "Cz": 2}
    sets = caps.get_sets(tmp_path / "cap.bvef", size=4)
    assert sets == {"channels 1-4": ["Fp1", "Cz", None, None]}


def test_table():
    assert {slug for slug, _ in caps.FILES.values()} == set(caps.ZIPS)
    assert {cap.value for cap in caps.Cap} == set(caps.FILES)
    assert (
        caps.Cap.CAC_64.value == "CAC-64"
        and caps.Cap.CACS_64_NO_REF.value == "CACS-64_NO_REF"
    )
    assert all(member.endswith(".bvef") for _, member in caps.FILES.values())
