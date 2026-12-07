# Research release record

The 300-question independent validation compared both frozen policies on two recorded streams per question. Its prespecified sizing analysis informed the 480-question live study. Three A6000 allocations then measured 480 live pairs using randomized execution order. The prior-art replay preserved the historical 232-question calibration and separate 300-question evaluation panels, froze its rules, and locked predictions before scoring. Verification includes the source amendments, raw data, analytical outputs and study-specific resource evidence. [Validation](../results/independent-validation/README.md) · [Live timing](../results/live-timing/README.md) · [Prior art](../results/sampling-comparison/README.md)

## Earlier presentation release

The poster comparison uses the first recorded candidate for every question in the fixed 300-question archive. Insomnia jobs `14278338` and `14278339` checked the archived votes, paired correctness and costs, and reproduced the results on CPU. The first candidate scored 279/300. The two-sample adaptive rule scored 284/300, with six gains and one loss relative to the first candidate. [Poster table](poster-sampling-v1.csv) · [Paired analysis](poster-sampling-v1.json)

Job `14278482` packaged source revision `812867a25210f995dfcd222c11e40aff305c2900` and verified all 286 ZIP entries. The extracted package reproduced the seven policy rows and paired scores. It includes the historical study logs, physical requests, and instructions for the live and topology analyses. [Release receipt](poster-results-v1-release.json) · [Complete ZIP](../exports/poster-results-v1.zip)
