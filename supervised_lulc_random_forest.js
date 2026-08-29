// ==========================================================
// AUTOMATIC SUPERVISED LULC CLASSIFICATION
// KOTA PALANGKA RAYA
//
// METHOD:
// Random Forest
//
// INPUT:
// Sentinel-2 SR Harmonized
//
// AUTOMATIC TRAINING REFERENCE:
// Dynamic World
//
// CLASSES:
// 1 = FOREST
// 2 = SWAMP / FLOODED VEGETATION
// 3 = SHRUBLAND
// 4 = WATER
// 5 = SETTLEMENT
// 6 = OPEN LAND
//
// IMPORTANT:
// NO MANUAL GEOMETRY REQUIRED
//
// CHANGE ONLY:
// var year = 2025;
// ==========================================================


// ==========================================================
// 1. STUDY AREA
// ==========================================================

var region = ee.FeatureCollection(
  'projects/neon-framing-487603-c9/assets/KECAMATAN_MHU'
);

var studyArea = region.geometry();

Map.centerObject(
  region,
  10
);

Map.addLayer(
  region,
  {
    color: 'red'
  },
  'Kota Palangka Raya'
);


// ==========================================================
// 2. SELECT YEAR
// ==========================================================

var year = 2025;


// ==========================================================
// 3. DATE
// ==========================================================

var startDate = ee.Date.fromYMD(
  year,
  1,
  1
);

var endDate = startDate.advance(
  1,
  'year'
);


print('==========================================');
print('AUTOMATIC SUPERVISED LULC');
print('Study Area: Kota Palangka Raya');
print('Year:', year);
print('==========================================');


// ==========================================================
// 4. SENTINEL-2 CLOUD MASK
// ==========================================================

function maskS2(image) {

  var scl = image.select('SCL');

  var mask = scl.eq(4)   // Vegetation
    .or(scl.eq(5))       // Bare soil
    .or(scl.eq(6))       // Water
    .or(scl.eq(7));      // Unclassified

  return image
    .updateMask(mask)
    .copyProperties(
      image,
      ['system:time_start']
    );
}


// ==========================================================
// 5. SENTINEL-2 COLLECTION
// ==========================================================

var s2 = ee.ImageCollection(
  'COPERNICUS/S2_SR_HARMONIZED'
)
.filterBounds(
  studyArea
)
.filterDate(
  startDate,
  endDate
)
.filter(
  ee.Filter.lt(
    'CLOUDY_PIXEL_PERCENTAGE',
    60
  )
)
.map(
  maskS2
);


print(
  'Sentinel-2 image count:',
  s2.size()
);


// ==========================================================
// 6. CREATE SENTINEL-2 COMPOSITE
// ==========================================================

var image = s2
  .median()
  .clip(
    studyArea
  );


// ==========================================================
// 7. SPECTRAL INDICES
// ==========================================================

// NDVI

var ndvi = image
  .normalizedDifference(
    ['B8', 'B4']
  )
  .rename(
    'NDVI'
  );


// NDWI

var ndwi = image
  .normalizedDifference(
    ['B3', 'B8']
  )
  .rename(
    'NDWI'
  );


// NDBI

var ndbi = image
  .normalizedDifference(
    ['B11', 'B8']
  )
  .rename(
    'NDBI'
  );


// ==========================================================
// 8. INPUT IMAGE FOR RANDOM FOREST
// ==========================================================

var inputImage = image
  .select([
    'B2',
    'B3',
    'B4',
    'B8',
    'B11',
    'B12'
  ])
  .addBands(
    ndvi
  )
  .addBands(
    ndwi
  )
  .addBands(
    ndbi
  );


// ==========================================================
// 9. DISPLAY SENTINEL-2
// ==========================================================

Map.addLayer(

  image,

  {
    bands: [
      'B4',
      'B3',
      'B2'
    ],

    min: 0,

    max: 3000

  },

  'Sentinel-2 True Color',

  true

);


// ==========================================================
// 10. LOAD DYNAMIC WORLD
// ==========================================================

var dw = ee.ImageCollection(
  'GOOGLE/DYNAMICWORLD/V1'
)
.filterBounds(
  studyArea
)
.filterDate(
  startDate,
  endDate
);


// ==========================================================
// 11. DYNAMIC WORLD MODE
// ==========================================================

var dwLabel = dw
  .select(
    'label'
  )
  .mode()
  .clip(
    studyArea
  );


// ==========================================================
// 12. DYNAMIC WORLD CONFIDENCE
// ==========================================================
//
// We calculate maximum class probability.
// Low-confidence pixels are removed from training.
//
// ==========================================================

var probabilityBands = [
  'water',
  'trees',
  'grass',
  'flooded_vegetation',
  'crops',
  'shrub_and_scrub',
  'built',
  'bare',
  'snow_and_ice'
];


var dwConfidence = dw
  .select(
    probabilityBands
  )
  .mean()
  .reduce(
    ee.Reducer.max()
  )
  .rename(
    'confidence'
  );


// ==========================================================
// 13. CREATE 6-CLASS TRAINING LABEL
// ==========================================================
//
// DYNAMIC WORLD:
//
// 0 = Water
// 1 = Trees
// 3 = Flooded Vegetation
// 5 = Shrub and Scrub
// 6 = Built
// 7 = Bare Ground
//
// MAPPING:
//
// 1 = Forest
// 2 = Swamp
// 3 = Shrubland
// 4 = Water
// 5 = Settlement
// 6 = Open Land
//
// ==========================================================

var trainingLabel = ee.Image(0)

  // Forest
  .where(
    dwLabel.eq(1),
    1
  )

  // Swamp
  .where(
    dwLabel.eq(3),
    2
  )

  // Shrubland
  .where(
    dwLabel.eq(5),
    3
  )

  // Water
  .where(
    dwLabel.eq(0),
    4
  )

  // Settlement
  .where(
    dwLabel.eq(6),
    5
  )

  // Open Land
  .where(
    dwLabel.eq(7),
    6
  )

  .rename(
    'class'
  );


// ==========================================================
// 14. REMOVE LOW-CONFIDENCE TRAINING PIXELS
// ==========================================================

var trainingLabelClean = trainingLabel
  .updateMask(
    dwConfidence.gte(0.60)
  )
  .updateMask(
    trainingLabel.gt(0)
  );


// ==========================================================
// 15. DISPLAY TRAINING REFERENCE
// ==========================================================

Map.addLayer(

  trainingLabelClean,

  {
    min: 1,

    max: 6,

    palette: [

      '006400', // Forest

      '00FFFF', // Swamp

      'ADFF2F', // Shrubland

      '0000FF', // Water

      'FF0000', // Settlement

      'D2B48C'  // Open Land

    ]

  },

  'Automatic Training Reference',

  false

);


// ==========================================================
// 16. CREATE TRAINING SAMPLES
// ==========================================================
//
// 500 samples per class
//
// Automatically generated.
// NO GEOMETRY REQUIRED.
//
// ==========================================================

var trainingImage = inputImage
  .addBands(
    trainingLabelClean
  );


var samples = trainingImage
  .stratifiedSample({

    numPoints:
      500,

    classBand:
      'class',

    region:
      studyArea,

    scale:
      10,

    classValues:
      [1, 2, 3, 4, 5, 6],

    classPoints:
      [500, 500, 500, 500, 500, 500],

    geometries:
      true,

    seed:
      42,

    tileScale:
      4

  });


print(
  'Total training samples:',
  samples.size()
);


// ==========================================================
// 17. SAMPLE DISTRIBUTION
// ==========================================================

print(
  'Training sample distribution:',
  samples.aggregate_histogram(
    'class'
  )
);


// ==========================================================
// 18. RANDOM SPLIT
// ==========================================================

var samplesRandom = samples
  .randomColumn(
    'random',
    42
  );


var trainingSamples =
  samplesRandom.filter(
    ee.Filter.lt(
      'random',
      0.70
    )
  );


var validationSamples =
  samplesRandom.filter(
    ee.Filter.gte(
      'random',
      0.70
    )
  );


print(
  'Training set:',
  trainingSamples.size()
);

print(
  'Validation set:',
  validationSamples.size()
);


// ==========================================================
// 19. RANDOM FOREST
// ==========================================================

var classifier =
  ee.Classifier.smileRandomForest({

    numberOfTrees:
      200,

    variablesPerSplit:
      null,

    minLeafPopulation:
      1,

    bagFraction:
      0.7,

    seed:
      42

  })
  .train({

    features:
      trainingSamples,

    classProperty:
      'class',

    inputProperties:
      inputImage.bandNames()

  });


// ==========================================================
// 20. CLASSIFY IMAGE
// ==========================================================

var classified = inputImage
  .classify(
    classifier
  )
  .clip(
    studyArea
  )
  .rename(
    'LULC'
  );


// ==========================================================
// 21. DISPLAY CLASSIFICATION
// ==========================================================

var lulcPalette = [

  '006400', // 1 Forest

  '00FFFF', // 2 Swamp

  'ADFF2F', // 3 Shrubland

  '0000FF', // 4 Water

  'FF0000', // 5 Settlement

  'D2B48C'  // 6 Open Land

];


Map.addLayer(

  classified,

  {

    min:
      1,

    max:
      6,

    palette:
      lulcPalette

  },

  'SUPERVISED LULC ' + year,

  true

);


// ==========================================================
// 22. VALIDATION
// ==========================================================

var validated =
  validationSamples.classify(
    classifier
  );


var confusionMatrix =
  validated.errorMatrix(
    'class',
    'classification'
  );


print(
  '=========================================='
);

print(
  'CONFUSION MATRIX',
  confusionMatrix
);

print(
  'OVERALL ACCURACY',
  confusionMatrix.accuracy()
);

print(
  'KAPPA',
  confusionMatrix.kappa()
);

print(
  'PRODUCER ACCURACY',
  confusionMatrix.producersAccuracy()
);

print(
  'USER ACCURACY',
  confusionMatrix.consumersAccuracy()
);

print(
  '=========================================='
);


// ==========================================================
// 23. AREA CALCULATION
// ==========================================================
//
// Unit = HECTARE
//
// ==========================================================

var areaImage =
  ee.Image.pixelArea()
  .divide(10000)
  .addBands(
    classified
  );


var areaStatistics =
  areaImage.reduceRegion({

    reducer:
      ee.Reducer.sum()
      .group({

        groupField:
          1,

        groupName:
          'class'

      }),

    geometry:
      studyArea,

    scale:
      10,

    maxPixels:
      1e13,

    tileScale:
      4

  });


print(
  'AREA STATISTICS (HECTARES)',
  areaStatistics
);


// ==========================================================
// 24. EXPORT LULC
// ==========================================================

Export.image.toDrive({

  image:
    classified.toByte(),

  description:
    'LULC_RF_Palangkaraya_' + year,

  folder:
    'LULC_RANDOM_FOREST',

  fileNamePrefix:
    'LULC_RF_Palangkaraya_' + year,

  region:
    studyArea,

  scale:
    10,

  maxPixels:
    1e13

});


// ==========================================================
// 25. EXPORT TRAINING SAMPLES
// ==========================================================

Export.table.toDrive({

  collection:
    samples,

  description:
    'Training_Samples_Palangkaraya_' + year,

  folder:
    'LULC_RANDOM_FOREST',

  fileNamePrefix:
    'Training_Samples_Palangkaraya_' + year,

  fileFormat:
    'SHP'

});


// ==========================================================
// 26. LEGEND
// ==========================================================

var legend = ui.Panel({

  style: {

    position:
      'bottom-left',

    padding:
      '10px 15px'

  }

});


legend.add(

  ui.Label({

    value:
      'SUPERVISED LULC ' + year,

    style: {

      fontWeight:
        'bold',

      fontSize:
        '16px',

      margin:
        '0 0 8px 0'

    }

  })

);


function addLegendRow(
  color,
  name
) {

  var colorBox = ui.Label({

    style: {

      backgroundColor:
        color,

      padding:
        '8px',

      margin:
        '0 0 5px 0'

    }

  });


  var description = ui.Label({

    value:
      name,

    style: {

      margin:
        '0 0 5px 6px'

    }

  });


  legend.add(

    ui.Panel({

      widgets: [

        colorBox,

        description

      ],

      layout:
        ui.Panel.Layout.Flow(
          'horizontal'
        )

    })

  );

}


addLegendRow(
  '#006400',
  '1 - Forest / Hutan'
);

addLegendRow(
  '#00FFFF',
  '2 - Swamp / Rawa'
);

addLegendRow(
  '#ADFF2F',
  '3 - Shrubland / Semak Belukar'
);

addLegendRow(
  '#0000FF',
  '4 - Water / Badan Air'
);

addLegendRow(
  '#FF0000',
  '5 - Settlement / Permukiman'
);

addLegendRow(
  '#D2B48C',
  '6 - Open Land / Lahan Terbuka'
);


Map.add(
  legend
);


// ==========================================================
// 27. FINAL MESSAGE
// ==========================================================

print('==========================================');
print('SUPERVISED RANDOM FOREST COMPLETE');
print('==========================================');

print(
  'Study Area: Kota Palangka Raya'
);

print(
  'Year:',
  year
);

print(
  'Method: Random Forest'
);

print(
  'Training: Automatic Dynamic World Reference'
);

print(
  '1 = Forest'
);

print(
  '2 = Swamp'
);

print(
  '3 = Shrubland'
);

print(
  '4 = Water'
);

print(
  '5 = Settlement'
);

print(
  '6 = Open Land'
);

print('==========================================');
