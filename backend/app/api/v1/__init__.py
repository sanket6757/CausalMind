from fastapi import APIRouter

from . import auth, causal, datasets, experiments, models, orgs, reports, investigations

router = APIRouter()
router.include_router(auth.router)
router.include_router(auth.users_router)
router.include_router(orgs.router)
router.include_router(datasets.router)
router.include_router(models.router)
router.include_router(causal.router)
router.include_router(experiments.router)
router.include_router(reports.router)
router.include_router(investigations.router)
