# Kiihtyvyys + GPS (Phyphox) — analyysi ja visualisointi

Tämä repo sisältää Streamlit-sovelluksen, joka lukee Phyphox-mittauksen (Linear Acceleration + Location) ja tuottaa vaaditut tunnusluvut ja kuvaajat.

## Käynnistys

1) Luo virtuaaliympäristö ja asenna riippuvuudet:

- `pip install -r requirements.txt`

2) Aja sovellus:

- `streamlit run app.py`

## Data

Helpoin tapa on käyttää sovelluksen tiedosto-uploaderia ja ladata Phyphoxista saatu Excel/CSV.

Vaihtoehtoisesti voit laittaa datat kansioon `data/raw/`.
