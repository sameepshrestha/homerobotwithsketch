; Containers with unknown state have neither is_open nor is_closed until observed.
(define (domain put_away)
  (:requirements :strips :typing)
  (:types
    item furniture waypoint - object
    surface container - furniture)

  (:predicates
    (robot_at ?w - waypoint)
    (serves ?w - waypoint ?f - furniture)
    (item_on ?i - item ?s - surface)
    (item_in ?i - item ?c - container)
    (holding ?i - item)
    (hand_free)
    (is_open ?c - container)
    (is_closed ?c - container))

  (:action move_to
    :parameters (?from - waypoint ?to - waypoint)
    :precondition (robot_at ?from)
    :effect (and (robot_at ?to) (not (robot_at ?from))))

  (:action grab_from_surface
    :parameters (?i - item ?s - surface ?w - waypoint)
    :precondition (and (robot_at ?w) (serves ?w ?s) (item_on ?i ?s) (hand_free))
    :effect (and (holding ?i) (not (item_on ?i ?s)) (not (hand_free))))

  (:action grab_from_container
    :parameters (?i - item ?c - container ?w - waypoint)
    :precondition (and (robot_at ?w) (serves ?w ?c) (item_in ?i ?c) (is_open ?c) (hand_free))
    :effect (and (holding ?i) (not (item_in ?i ?c)) (not (hand_free))))

  (:action put_on
    :parameters (?i - item ?s - surface ?w - waypoint)
    :precondition (and (robot_at ?w) (serves ?w ?s) (holding ?i))
    :effect (and (item_on ?i ?s) (hand_free) (not (holding ?i))))

  (:action put_in
    :parameters (?i - item ?c - container ?w - waypoint)
    :precondition (and (robot_at ?w) (serves ?w ?c) (holding ?i) (is_open ?c))
    :effect (and (item_in ?i ?c) (hand_free) (not (holding ?i))))

  (:action open
    :parameters (?c - container ?w - waypoint)
    :precondition (and (robot_at ?w) (serves ?w ?c) (is_closed ?c) (hand_free))
    :effect (and (is_open ?c) (not (is_closed ?c))))

  (:action close
    :parameters (?c - container ?w - waypoint)
    :precondition (and (robot_at ?w) (serves ?w ?c) (is_open ?c) (hand_free))
    :effect (and (is_closed ?c) (not (is_open ?c)))))
