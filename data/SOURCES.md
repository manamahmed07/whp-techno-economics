# Data sources

Every number in the CSV files in this directory was transcribed by hand from
a public document retrieved on **2026-12-31**. Nothing here was taken from
memory or estimated. The original PDF and HTML files are not redistributed
in this repository; only the small tables needed by `examples/real_case.py`
and `tests/test_real_data.py` are.

Check the values against the originals before relying on them: they are
transcriptions, and the publishers revise these documents.

## 1. EPA, "Waste Heat to Power Systems" (April 2022 edition)

| | |
|---|---|
| Publisher | U.S. Environmental Protection Agency, Combined Heat and Power Partnership |
| Title | Waste Heat to Power Systems |
| Edition | "Last Updated: April 2022" (page 9) |
| URL | https://www.epa.gov/sites/default/files/2015-07/documents/waste_heat_to_power_systems.pdf |
| Retrieved | 2026-12-31 |
| Licence | Work of the U.S. federal government; not subject to copyright in the United States (17 U.S.C. 105) |

Values used:

| File | Values | Location in source | Data year |
|---|---|---|---|
| `epa_whp_fact_sheet_table1.csv`, rows `2022-04` | ORC and SRC installed cost ranges ($/kW), ORC amortized capital range ($/kWh), ORC and SRC O&M cost ranges ($/kWh), ORC total power cost range ($/kWh) | Table 1, "WHP Cost Comparison", page 5. The table credits "Combined Heat and Power Technology Fact Sheet Series: Waste Heat to Power, U.S. DOE, 2021". | Not stated; the table cites a 2021 source |
| `epa_whp_fact_sheet_assumptions.csv`, row `2022-04` | Amortization period 10 years, cost of capital 15 %, 7,500 annual operating hours | "Economics" section, page 6, and footnote 10 | n/a |

Transcription notes: in Table 1 the "Amortized Capital" and "Total Power
Cost" rows have a value only in the ORC column; the SRC cells are empty.
The document does not state the dollar year of the costs.

## 2. EPA, "Waste Heat to Power Systems" (May 2012 edition)

| | |
|---|---|
| Publisher | U.S. Environmental Protection Agency, Combined Heat and Power Partnership |
| Title | Waste Heat to Power Systems |
| Edition | "Last Updated: May 30, 2012" (page 9) |
| URL | https://19january2017snapshot.epa.gov/sites/production/files/2015-07/documents/waste_heat_to_power_systems.pdf (EPA's archived 19 January 2017 web snapshot) |
| Retrieved | 2026-12-31 |
| Licence | Work of the U.S. federal government; not subject to copyright in the United States (17 U.S.C. 105) |

Values used:

| File | Values | Location in source | Data year |
|---|---|---|---|
| `epa_whp_fact_sheet_table1.csv`, rows `2012-05` | Installed cost range ($/kW), amortized capital range ($/kWh), O&M cost range ($/kWh), total power cost range ($/kWh); one column for all Rankine-cycle systems | Table 1, "Waste Heat to Power Cost Comparison", page 6 ("Source: ICF International estimates, 2012") | 2012 |
| `epa_whp_fact_sheet_assumptions.csv`, row `2012-05` | Amortization period 10 years, cost of capital 15 %, 7,500 annual operating hours | "Economics" section, page 6, and footnote 14 | n/a |

This older edition is included because its amortized-capital and total-cost
ranges are identical to those printed in the 2022 edition, while its
installed-cost and O&M ranges differ. See the README section "Test with real
data".

## 3. DOE, "Waste Heat to Power" fact sheet (April 2021)

| | |
|---|---|
| Publisher | U.S. Department of Energy, Office of Energy Efficiency and Renewable Energy |
| Title | Combined Heat and Power Technology Fact Sheet Series: Waste Heat to Power |
| Document number | DOE/EE-2347, April 2021 |
| URL | https://betterbuildingssolutioncenter.energy.gov/sites/default/files/attachments/Waste_Heat_to_Power_Fact_Sheet.pdf |
| Retrieved | 2026-12-31 |
| Licence | U.S. federal government publication. The table is credited "Source: ICF" (a DOE contractor); only the numerical values are transcribed here, with attribution. |

Values used:

| File | Values | Location in source | Data year |
|---|---|---|---|
| `doe_whp_fact_sheet_2021_table4.csv` | Installed capital cost ($/kW) and O&M cost ($/kWh) for steam Rankine cycle and organic Rankine cycle in five size classes (50-500 kW, 500-1,000 kW, 1-5 MW, 5-20 MW, >20 MW) | Table 4, "Estimated WHP Capital and O&M Costs", page 4 | Not stated; published April 2021 |

The fact sheet says these costs "are based predominantly on information
obtained from equipment suppliers" and "may vary significantly based on
site-specific conditions". It gives no cost of power, discount rate or
operating hours.

## 4. EIA, Electric Power Annual, Table 2.10

| | |
|---|---|
| Publisher | U.S. Energy Information Administration |
| Title | Electric Power Annual (edition "With Data for 2025", release date shown on the EIA page: October 21, 2026) |
| Table | Table 2.10, "Average Price of Electricity to Ultimate Customers by End-Use Sector, by State, 2025 and 2024 (Cents per Kilowatthour)" |
| URL | https://www.eia.gov/electricity/annual/html/epa_02_10.html |
| Underlying survey | Form EIA-861, Annual Electric Power Industry Report (source note of the table) |
| Retrieved | 2026-12-31 |
| Licence | Work of the U.S. federal government; public domain. EIA asks that it be acknowledged as the source. |

Values used:

| File | Values | Location in source | Data year |
|---|---|---|---|
| `eia_epa2025_table2_10_industrial_price.csv` | Industrial-sector average price, cents/kWh, for U.S. Total, California, Indiana, Louisiana, Ohio, Pennsylvania and Texas | Table 2.10, columns "Industrial, Year 2025" and "Industrial, Year 2024" | 2025 and 2024 |

Retrieval note: the EIA page refused a plain command-line download (HTTP
403), so the table was read through a web-page fetch tool. The seven rows
kept here were read twice in separate requests and agreed both times. Other
states were read only once and are therefore not included.

What this price is: total revenue from industrial customers divided by
total sales to them. It includes demand charges, fixed charges and taxes
collected by the utility, so it is not the marginal energy rate that on-site
generation would displace at a particular plant.

## Not obtained

* No source giving a published payback or internal rate of return for a
  specific waste-heat-to-power project was retrieved, so no payback or IRR
  comparison is made.
* No financial parameters (tax rate, depreciation rules, debt terms,
  inflation) were retrieved from a public source. The real-data cases leave
  those inputs at their neutral defaults and say so.
* The NREL Annual Technology Baseline and the EPA "Catalog of CHP
  Technologies" were not retrieved and are not used.
