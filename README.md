# asif-hycom

The HYCOM maps for [ASIF Charts](https://freegrasss.github.io/asif-charts-demo/hycom.html), the companion site of the [Arctic Sea Ice Forum](https://forum.arctic-sea-ice.net/).

`hycom.py` reads the ice and ocean model of the US Navy (ESPC-D V02, HYCOM + CICE) from [HYCOM.org](https://www.hycom.org/), three times a day, and turns it into maps that the page colours itself. How that works is explained at the top of the script. The page and its code (`hycom.js`) are in the repository of the site.

The maps are published through GitHub Pages and are not kept in git. Data: approved for public release, distribution unlimited.

`under.py` and `profilers.py` make the numbers of the page "Under the sea" (under.html): the water from the surface to the bottom in the same model, and the
instruments of the Woods Hole Oceanographic Institution that hang under the ice. They go to the folder `under/` of this website.
