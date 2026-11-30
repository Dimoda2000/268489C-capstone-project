# System architecture

Component-view diagram: [PNG](system_architecture_component.png) | [editable SVG](system_architecture_component.svg).

```mermaid
flowchart TD
    subgraph Sources["Public data sources"]
        JMP["WHO/UNICEF JMP 2025<br/>world household file (xlsx)"]
        WDI["World Bank WDI API<br/>7 indicators"]
    end
    subgraph Pipeline["run_pipeline.py (src/)"]
        L["data_loader.py<br/>download + cache"]
        P["preprocessing.py<br/>ISO3 join · quality checks<br/>causal forward-fill · missingness report"]
        F["feature_engineering.py<br/>levels · gaps · momentum<br/>target distance · socio · context<br/>(only years ≤ t)"]
        T["target.py<br/>off-track label (t → t+6)<br/>slowdown label · trend-rule baseline"]
        TR["train.py<br/>temporal split + embargo<br/>B0 / B1 / LR / RF / XGBoost<br/>ablation · country CV · rolling origin"]
        EV["evaluate.py<br/>metrics · bootstrap CI · McNemar · plots"]
        X["explain.py<br/>SHAP · LR coefficients · LIME"]
        PR["predict.py<br/>2024 → 2030 outlook"]
    end
    subgraph Artefacts
        D[("data/processed<br/>panel · dataset · predictions · SHAP")]
        M[("models/*.joblib")]
        R[("reports/ csv + figures")]
    end
    APP["WASHGuard Streamlit app<br/>Dashboard · Country Explorer · Global Map<br/>Risk Drivers · Model Performance · Methodology"]
    TEST["tests/test_leakage.py"]

    JMP --> L
    WDI --> L
    L --> P --> F --> T --> TR
    TR --> EV --> R
    TR --> M
    M --> PR --> D
    M --> X --> D
    X --> R
    P --> D
    D --> APP
    R --> APP
    TEST -.checks.-> F
    TEST -.checks.-> T
```

The temporal protocol runs from origin *t* to outcome *t*+6:

```
origin years   2005 2006 2007 2008 | 2009 2010 | 2011-2015 | 2016 2017 2018 | 2024
role           ------ train ------ |   val     | embargoed | ---- test ---- | deploy (→2030)
outcome year   2011 ........  2014 | 2015 2016 |           | 2022 ..... 2024| 2030 (unknown)
```
