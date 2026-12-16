# The typeface of the M3 page (version 2)

Noto Sans Hebrew 3.001, the variable font (width 62.5 to 100, weight 100 to 900), in the two pieces the page uses,
exactly as Google Fonts served them on 16.12.2026:

| file | what is in it | bytes | came from | SHA-256 |
|---|---|---|---|---|
| `NotoSansHebrew-hebrew.woff2` | the Hebrew letters | 17,220 | `https://fonts.gstatic.com/s/notosanshebrew/v50/or35Q7v33eiDljA1IufXTtVf7V6Rlk81aMv3Y75rxQ.woff2` | `95833652549ebb0b9e4962fd332043f842c2d0ba6d43afe411156d8439d211a6` |
| `NotoSansHebrew-latin.woff2` | Latin letters, digits, punctuation | 34,112 | `https://fonts.gstatic.com/s/notosanshebrew/v50/or35Q7v33eiDljA1IufXTtVf7V6Rlk01aMv3Y74.woff2` | `c6de142788deb463da415254ae3df0913ba7ddd0bcaf919c4b47260f59030601` |

`scripts/m3_page_v2.py` puts both files inside `docs/v2/index.html` (base64), with the character ranges Google's own
stylesheet gives them. So the page asks no other server for anything, and its title never shows in another font first.

Licence: the SIL Open Font License 1.1, in `OFL.txt` (the copyright line is the one written inside the font files;
the licence text is the standard one). The files are unchanged; do not edit them, download them again instead.
