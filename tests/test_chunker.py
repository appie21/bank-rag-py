from rag import chunk_doc, load_cases, load_chunks


def test_heading_becomes_chunk_heading():
    text = "# Title\n\n## Fees\nThe fee is INR 10.\n\n## Limits\nThe limit is 5.\n"
    chunks = chunk_doc("d", "Title", text)
    assert [c.heading for c in chunks] == ["Fees", "Limits"]


def test_long_paragraph_is_split_with_overlap():
    words = " ".join(f"w{i}" for i in range(200))
    chunks = chunk_doc("d", "T", "## H\n" + words)
    assert len(chunks) == 3
    assert chunks[0].text.split()[-15:] == chunks[1].text.split()[:15]


def test_heldout_loads_and_marks_out_of_scope():
    cases = load_cases("data/heldout.tsv")
    assert len(cases) == 50
    assert sum(1 for c in cases if c[2] is None) == 10


def test_corpus_loads():
    assert len(load_chunks()) > 20
