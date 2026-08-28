from preprocess import EMNISTPreprocessor


def main():

    processor = EMNISTPreprocessor()
    processor.process_dataset()


if __name__ == "__main__":
    main()