# Kirchhoff coupling between substations

When current is sheddings at one substation, Kirchhoff's current law redistributes
the remaining load across parallel paths. The redistribution coefficient depends
on impedance ratios and ranges from 0.2 to 0.5 for typical urban grids.

For the simulator we use a fixed 0.35 redistribution coefficient to the two
nearest neighbours (ring topology).
