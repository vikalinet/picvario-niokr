"""GET/PUT/DELETE /brands — словарь брендов.

Заявка (стр. 6) относит установку и изменение словарей к действиям оператора,
поэтому словарь правится через интерфейс, а не только файлом на диске.

Изменения записываются в config/brands.json сразу: словарь мал, правится редко,
и держать его отдельно в памяти означало бы завести второй источник истины.
Проверка целостности выполняется до записи — противоречивый словарь на диск не
попадает.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from logo_service.brands import Brand as BrandRecord
from logo_service.brands import BrandDictionary, BrandDictionaryError
from logo_service.schemas import Brand, BrandDictionaryView

router = APIRouter(tags=["brands"])


def _view(dictionary: BrandDictionary) -> BrandDictionaryView:
    brands = [
        Brand(
            id=b.id,
            name=b.name,
            classes=list(b.classes),
            synonyms=list(b.synonyms),
            forbidden_with=list(b.forbidden_with),
        )
        for b in sorted(dictionary.brands.values(), key=lambda b: b.id)
    ]
    return BrandDictionaryView(
        brands=brands,
        total_brands=len(brands),
        total_classes=sum(len(b.classes) for b in brands),
        brands_with_variants=sum(1 for b in brands if len(b.classes) > 1),
    )


@router.get("/brands", response_model=BrandDictionaryView)
def list_brands() -> BrandDictionaryView:
    return _view(BrandDictionary.load())


@router.get("/brands/search", response_model=Brand)
def search_brand(q: str) -> Brand:
    """Поиск по названию, синониму, идентификатору или имени класса.

    Отдельный маршрут, а не параметр к списку: в Picvario ищут бренд по
    названию, и ответом должен быть один бренд, а не отфильтрованный список.
    """
    found = BrandDictionary.load().find(q)
    if not found:
        raise HTTPException(status_code=404, detail=f"Бренд по запросу «{q}» не найден")
    return Brand(
        id=found.id,
        name=found.name,
        classes=list(found.classes),
        synonyms=list(found.synonyms),
        forbidden_with=list(found.forbidden_with),
    )


@router.put("/brands/{brand_id}", response_model=BrandDictionaryView)
def upsert_brand(brand_id: str, brand: Brand) -> BrandDictionaryView:
    if brand.id != brand_id:
        raise HTTPException(
            status_code=422,
            detail=f"Идентификатор в адресе ({brand_id}) и в теле ({brand.id}) различаются",
        )
    dictionary = BrandDictionary.load()
    try:
        dictionary.upsert(
            BrandRecord(
                id=brand.id,
                name=brand.name,
                classes=tuple(brand.classes),
                synonyms=tuple(brand.synonyms),
                forbidden_with=tuple(brand.forbidden_with),
            )
        )
    except BrandDictionaryError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    dictionary.save()
    return _view(dictionary)


@router.delete("/brands/{brand_id}", response_model=BrandDictionaryView)
def delete_brand(brand_id: str) -> BrandDictionaryView:
    dictionary = BrandDictionary.load()
    if not dictionary.remove(brand_id):
        raise HTTPException(status_code=404, detail=f"Бренд «{brand_id}» не найден")
    dictionary.save()
    return _view(dictionary)
