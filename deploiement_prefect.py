from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow,
    clean_flow,
    code_flow,
    evaluate_flow,
    install_flow,
    predict_flow,
    train_flow,
)

TZ = "Africa/Tunis"

if __name__ == "__main__":
    serve(
        # Avec planification
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedule=Cron("0 2 * * *", timezone=TZ),  # chaque nuit à 2h
            tags=["full-pipeline", "mlops"],
        ),
        train_flow.to_deployment(
            name="ml-pipeline-train",
            schedule=Cron("0 3 * * 1", timezone=TZ),  # lundi à 3h
            tags=["training", "mlops"],
        ),
        predict_flow.to_deployment(
            name="ml-pipeline-predict",
            schedule=Cron("0 * * * *", timezone=TZ),  # toutes les heures
            tags=["prediction", "mlops"],
        ),
        # Sans planification : lancement manuel
        code_flow.to_deployment(name="ml-pipeline-code", tags=["code", "mlops"]),
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate", tags=["evaluation", "mlops"]
        ),
        install_flow.to_deployment(name="ml-pipeline-install", tags=["setup", "mlops"]),
        clean_flow.to_deployment(name="ml-pipeline-clean", tags=["maintenance", "mlops"]),
    )
