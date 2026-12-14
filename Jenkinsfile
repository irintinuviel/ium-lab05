// Lab 8 - pipeline CI projektu ML (pipeline jako kod)
pipeline {
    // Checkout odbywa się na węźle Jenkinsa (ma gita),
    // pozostałe etapy w kontenerze z obrazu z lab. 5
    agent any

    options {
        skipDefaultCheckout()       // pobranie kodu robi jawnie etap Checkout
    }

    // konfiguracja pipeline'u ML (jak env w ci.yml z lab. 6)
    environment {
        DATA_PATH     = 'data/wine.csv'
        TARGET_COLUMN = 'target'
        TEST_SIZE     = '0.2'
        RANDOM_SEED   = '42'
        MODEL_TYPE    = 'logistic_regression'
        MAX_ITER      = '1000'
        C             = '1.0'
        N_ESTIMATORS  = '100'
        MODEL_PATH    = 'models/model.pkl'
        RESULTS_PATH  = 'results/wyniki.txt'
        METRICS_PATH  = 'results/metrics.json'
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm        // repozytorium i gałąź z konfiguracji joba
            }
        }

        stage('CI w kontenerze ium-train') {
            agent {
                docker {
                    image 'ium-train:1.0'   // obraz z lab. 5 (Python 3.11 + uv + biblioteki)
                    reuseNode true          // ten sam workspace co etap Checkout
                }
            }
            stages {
                stage('Build') {
                    steps {
                        // wariant 1: zwykły requirements.txt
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
                stage('Train') {
                    steps {
                        // data_prep -> train -> evaluate, model w models/model.pkl
                        sh 'uv run python src/run_pipeline.py'
                    }
                }
            }
        }
    }

    post {
        success {
            // tylko model z przebiegu, w którym wszystkie etapy przeszły
            archiveArtifacts artifacts: 'models/model.pkl, results/wyniki.txt, results/metrics.json',
                             fingerprint: true
        }
        failure {
            echo 'Pipeline zatrzymany - model NIE został zarchiwizowany.'
        }
    }
}
