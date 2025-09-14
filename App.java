package com.example;

import ai.djl.ModelException;
import ai.djl.inference.Predictor;
import ai.djl.modality.Classifications;
import ai.djl.modality.cv.Image;
import ai.djl.modality.cv.ImageFactory;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ModelZoo;
import ai.djl.repository.zoo.ZooModel;

import java.io.IOException;

public class App {
    public static void main(String[] args) throws IOException, ModelException {
        // Load an image (replace with any image URL)
        String imageUrl = "https://resources.djl.ai/images/kitten.jpg";
        Image img = ImageFactory.getInstance().fromUrl(imageUrl);

        // Load a pretrained ResNet model from DJL's model zoo
        Criteria<Image, Classifications> criteria = Criteria.builder()
                .setTypes(Image.class, Classifications.class)
                .optEngine("PyTorch")
                .optModelUrls("djl://ai.djl.pytorch/resnet")
                .build();

        try (ZooModel<Image, Classifications> model = ModelZoo.loadModel(criteria);
             Predictor<Image, Classifications> predictor = model.newPredictor()) {

            Classifications result = predictor.predict(img);

            System.out.println("Top-5 Predictions:");
            result.topK(5).forEach(c -> 
                System.out.printf("%s : %.2f%% %n", 
                    c.getClassName(), 
                    c.getProbability() * 100)
            );
        }
    }
}
