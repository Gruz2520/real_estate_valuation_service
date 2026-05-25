from src.data_preprocessing import build_preprocessing_pipeline, clean_data, load_data


def test_preprocessing_pipeline_created():
    pipeline = build_preprocessing_pipeline()
    assert pipeline is not None
    assert len(pipeline.transformers) == 2


def test_cleaned_data_is_not_empty():
    df = clean_data(load_data())
    assert not df.empty
    assert (df["total_area"] > 0).all()
    assert (df["price"] > 0).all()
