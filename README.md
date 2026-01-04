# Kiihtyvyys + GPS (Phyphox) — analyysi ja visualisointi

Tämä repo sisältää Streamlit-sovelluksen, joka lukee Phyphox-mittauksen (Linear Acceleration + Location) ja tuottaa vaaditut tunnusluvut ja kuvaajat.

## Käynnistys

1) Luo virtuaaliympäristö ja asenna riippuvuudet:

- `pip install -r requirements.txt`

2) Aja sovellus:

- `streamlit run app.py`

## Ajo suoraan GitHubista (vaatimus: `streamlit run <url>`)

Jos repo on julkinen, voit ajaa sovelluksen suoraan lataamalla `app.py` GitHub RAW -URL:sta:

- `streamlit run https://raw.githubusercontent.com/<user>/<repo>/<branch>/app.py`

Huom: kun ajat näin, data ei ole paikallisena tiedostona. Sovelluksessa voit ladata datan:

- uploadilla sivupalkista, tai
- antamalla datatiedostojen GitHub RAW -URL:t (CSV tai Excel).

## Data

Helpoin tapa on käyttää sovelluksen tiedosto-uploaderia ja ladata Phyphoxista saatu Excel/CSV.

Vaihtoehtoisesti voit laittaa datat kansioon `data/raw/`.

Jos data on GitHubissa, käytä RAW-linkkejä (muotoa `https://raw.githubusercontent.com/...`).
