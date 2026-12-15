// Lab 9 - pełny potok ML: Checkout -> Build -> Lint -> Test
//         -> Data prep -> Train -> Evaluate (próg jakości) -> archiwizacja
pipeline {
    // Checkout na węźle Jenkinsa (ma gita), pozostałe etapy w kontenerze z lab. 5
    agent any

    options {
        skipDefaultCheckout()       // pobranie kodu robi jawnie etap Checkout
    }

    // wartość podawana przy starcie: Build with Parameters
    parameters {
        string(name: 'REG_C', defaultValue: '1.0',
               description: 'Siła regularyzacji C regresji logistycznej (liczba > 0)')
    }

    environment {
        DATA_PATH     = 'data/wine.csv'
        TARGET_COLUMN = 'target'
        TEST_SIZE     = '0.2'
        RANDOM_SEED   = '42'
        MODEL_TYPE    = 'logistic_regression'
        MAX_ITER      = '1000'
        MODEL_PATH    = 'models/model.pkl'
        RESULTS_PATH  = 'results/wyniki.txt'
        METRICS_PATH  = 'results/metrics.json'
        MIN_ACCURACY  = '0.90'      // próg jakości modelu (etap Evaluate)
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('Potok ML w kontenerze ium-train') {
            agent {
                docker {
                    image 'ium-train:1.0'   // obraz z lab. 5
                    reuseNode true          // ten sam workspace co Checkout
                }
            }
            stages {
                stage('Build') {
                    steps {
                        sh 'uv pip install --system -r requirements.txt'
                    }
                }
                stage('Lint') {
                    steps {
                        sh 'uv run ruff format --check .'
                        sh 'uv run ruff check .'
                    }
                }
                stage('Test') {
                    steps {
                        sh 'uv run pytest -v'
                    }
                }
                stage('Data prep') {
                    steps {
                        sh 'uv run python src/data_prep.py'
                    }
                }
                stage('Train') {
                    steps {
                        // parametr trafia do powłoki jako zmienna środowiskowa
                        sh 'uv run python src/train.py --C "$REG_C"'
                    }
                }
                stage('Evaluate') {
                    steps {
                        // kod wyjścia 1, gdy accuracy < MIN_ACCURACY
                        sh 'uv run python src/evaluate.py --min-accuracy "$MIN_ACCURACY"'
                    }
                }
            }
        }
    }

    post {
        success {
            // model i liczby, które go opisują - zawsze razem, w jednym przebiegu
            archiveArtifacts artifacts: 'models/model.pkl, results/metrics.json, results/wyniki.txt',
                             fingerprint: true
        }
        failure {
            echo 'Pipeline zatrzymany - model NIE został zarchiwizowany.'
        }
    }
}
