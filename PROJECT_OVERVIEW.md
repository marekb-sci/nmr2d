## Goal

The goal is to reconstruct shifts of the peaks during the measurement.

Why? They give information about the protein dynamics in changing environment.

Typical usage: user have a list of assigned peaks in standard conditions, e.g. temperature 25 C. The user wants to know: which peaks (assigned to amino acids) move more and which less. Typically the user is not interested in the non-assigned peaks.

Non typical usage (rare): the user looks at peaks movement without peak list, assesing environment influence on the protein but without knowledge which parts of the protein are affected.


## Evaluation

- recall of known peaks
- correlation between real peaks shifts and the predicted
- spectrum reconstruction accuracy

## Experimental data

Location: data/

Peak lists are not complete, they contain a subset of observed peaks and protein amino acids

data/calibration contains measurements of the temperature curves during heating

### 1st spectrometer (Brucker)

Proteins: GB3 and PDZ.

Location: `data/ETH/<protein dir>`

Measurements
- constant temperatures
- exponential temperature change (simple heating)
- cycle temperature change (heating -> cooling)
- linear temperature change

### 2nd spectrometer (Varian)

GB1 protein

Location: `data/GB1`


- constant temperatures
- exponential temperature change (simple heating)


