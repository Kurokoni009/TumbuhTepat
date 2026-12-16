DOCKER_USER ?= kurokono009
TAG ?= v1

.PHONY: build push deploy status self-heal clean

build:
	docker compose -f docker/compose.yaml build

push:
	docker tag docker-plant-ai-service:latest $(DOCKER_USER)/tumbuhtepat-ai:$(TAG)
	docker tag docker-plant-backend:latest $(DOCKER_USER)/tumbuhtepat-backend:$(TAG)
	docker tag docker-plant-frontend:latest $(DOCKER_USER)/tumbuhtepat-frontend:$(TAG)
	docker push $(DOCKER_USER)/tumbuhtepat-ai:$(TAG)
	docker push $(DOCKER_USER)/tumbuhtepat-backend:$(TAG)
	docker push $(DOCKER_USER)/tumbuhtepat-frontend:$(TAG)

deploy:
	kubectl apply -f k8s/

status:
	kubectl get pods,svc,pvc,hpa

self-heal:
	kubectl delete pod -l app=plant-ai-service
	kubectl get pods -w

clean:
	kubectl delete -f k8s/